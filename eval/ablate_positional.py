"""
Positional mean ablation of the memory table (owner's decision of 01.10, late evening).

The table's contribution α·v is replaced by its mean over the batch at the same position --
(i) only on the span of a NAME, or (ii) everywhere except the span of a name. The name span is an
oracle: the first three tokens of every name of the stand identify it (unique for all 20 000,
checked 01.10), and its length comes from the generator's token ids.

    python eval/ablate_positional.py out/rv_R4p_s1_lr1.5e-3 --data $KNOWBITS_DATA_ROOT/bios/N20000_s1

Measured per slice: recall of bio-only people (canonical prompts), the share of VALID answers
(the continuation is the value of that attribute for SOME person of the stand -- the model
answers in kind, right or wrong), κ of QA people and the share of unparsed answers. Written
atomically to ablate_pos.json. Evaluation only.

Within a recall batch every prompt has the same length and the same tail, so the name sits at
the same positions in every row. In a question batch the two names may sit at different
positions in different rows; the mean at a position then mixes name and non-name rows -- an
approximation, named here.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.bios.loader import BiosData                    # noqa: E402
from data.bios.tokenizer import BPETokenizer, path_in    # noqa: E402
from eval import compose                                 # noqa: E402
from eval.ablate_memory import load                      # noqa: E402
from eval.knowbits import ATTRS, BitsEvaluator           # noqa: E402


class NameSpans:
    """ Marks the token positions of every name of the stand in a batch of token ids. """

    def __init__(self, name_ids, vocab, device):
        firsts = {}
        for ids in name_ids:
            ids = [int(t) for t in ids]
            firsts[self._code(ids[0], ids[1], ids[2], vocab)] = len(ids)
        codes = sorted(firsts)
        self.vocab = vocab
        self.codes = torch.tensor(codes, dtype=torch.long, device=device)
        self.lens = torch.tensor([firsts[c] for c in codes], dtype=torch.long, device=device)
        self.max_len = int(self.lens.max())

    @staticmethod
    def _code(a, b, c, v):
        return (a * v + b) * v + c

    def __call__(self, idx):
        """ (B, T) -> (B, T) bool, True on the tokens of a name. """
        B, T = idx.shape
        x = idx.to(torch.long)
        if T < 3:
            return torch.zeros_like(x, dtype=torch.bool)
        code = (x[:, :-2] * self.vocab + x[:, 1:-1]) * self.vocab + x[:, 2:]   # starts at t
        pos = torch.searchsorted(self.codes, code).clamp_max(len(self.codes) - 1)
        hit = self.codes[pos] == code
        length = torch.where(hit, self.lens[pos], torch.zeros_like(pos))
        mask = torch.zeros(B, T, dtype=torch.bool, device=x.device)
        for d in range(self.max_len):         # a name starting at s covers s .. s+len-1
            on = hit & (d < length)
            w = min(T - 2, T - d)
            mask[:, d:d + w] |= on[:, :w]
        return mask


def positional_mean(model, spans, where):
    """ where='name': ablate only on name spans; 'rest': ablate everywhere except them. """
    orig = model.memory.forward

    def fwd(h, idx, it=0):
        m = orig(h, idx, it) - h
        on = spans(idx)
        if where == 'rest':
            on = ~on
        mean = m.mean(0, keepdim=True).expand_as(m)
        return h + torch.where(on[..., None], mean, m)
    model.memory.forward = fwd
    return orig


@torch.no_grad()
def recall_and_validity(ev, model, data):
    """ Per attribute: accuracy (the person's own value) and validity (some person's value). """
    values = {a: {p.values[a] for p in data.people} for a in ATTRS}
    acc, valid = {}, {}
    for a in ATTRS:
        idxs = ev.population
        gen = ev._greedy(model, [ev.prompt(i, a) for i in idxs], ev.max_value_len[a] + 1)
        texts = [data.tok.decode(g).split('.')[0].strip() for g in gen]
        acc[a] = sum(t == data.people[i].values[a] for t, i in zip(texts, idxs)) / len(idxs)
        valid[a] = sum(t in values[a] for t in texts) / len(idxs)
    return acc, valid


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--data', required=True)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--limit', type=int, default=0, help='QA pairs; 0 = all 5000')
    ap.add_argument('--persons', type=int, default=0, help='recall subsample (tests only)')
    ap.add_argument('--batch-size', type=int, default=64)
    a = ap.parse_args(argv)

    model, ckpt = load(a.run_dir, a.device)
    assert model.memory is not None, 'no memory in this model'
    data = BiosData(a.data, block_size=model.config.block_size)
    bio_path = os.path.join(a.data, 'bio_only.npy')
    people = np.load(bio_path).tolist() if os.path.exists(bio_path) else None
    ev = BitsEvaluator(data, device=a.device, population=people, subsample=a.persons or 2000)
    if a.persons:
        ev.population = ev.subsample
    tok = BPETokenizer.load(path_in(a.data))
    qa = [json.loads(l) for l in open(os.path.join(a.data, 'eval_qa.jsonl'))]
    qa = qa[:a.limit] if a.limit else qa
    spans = NameSpans(data.name_ids, model.config.vocab_size, a.device)

    out = {'run': os.path.basename(os.path.normpath(a.run_dir)), 'at_iter': ckpt.get('iter_num'),
           'T': model.config.loop_iters, 'n_persons': len(ev.population), 'n_qa': len(qa),
           'evaluator_sha': compose.evaluator_sha()}
    for where in ('none', 'name', 'rest'):
        orig = positional_mean(model, spans, where) if where != 'none' else None
        acc, valid = recall_and_validity(ev, model, data)
        r = compose.evaluate(model, qa, tok, a.device, a.batch_size)
        out[where] = {'recall': min(acc.values()), 'acc_by_attr': acc,
                      'valid': min(valid.values()), 'valid_by_attr': valid,
                      'kappa_qa': 2 * r['choice_accuracy'] - 1, 'unparsed_qa': r['unparsed_rate'],
                      'facts_qa': r['facts_accuracy']}
        if orig is not None:
            model.memory.forward = orig
    path = os.path.join(a.run_dir, 'ablate_pos.json')
    with open(path + '.tmp', 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    os.replace(path + '.tmp', path)
    for where, label in (('none', 'без абляции'), ('name', '(i) на имени'), ('rest', '(ii) кроме имени')):
        m = out[where]
        print(f"{out['run']} {label:>17}: recall {100 * m['recall']:5.1f} %, валидных "
              f"{100 * m['valid']:5.1f} %, κ QA {100 * m['kappa_qa']:6.1f} %, "
              f"неразобрано {100 * m['unparsed_qa']:5.1f} %")
    return 0


if __name__ == '__main__':
    sys.exit(main())
