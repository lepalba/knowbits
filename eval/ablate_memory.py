"""
Ablation of the memory table on a trained checkpoint (owner's decision of 01.10): the module's
output is zeroed (α_t <- 0, the residual passes through untouched) and recall and κ are measured
with and without it, at the trained number of passes. Evaluation only.

    python eval/ablate_memory.py out/rv_R4p_s2_lr1.5e-3 --data $KNOWBITS_DATA_ROOT/bios/N20000_s1

The question it answers: did the facts live in the table (recall falls to chance without it) or
in the weights (recall stays high)? Written atomically to ablate_memory.json.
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
from eval.knowbits import BitsEvaluator                  # noqa: E402
from model import GPT, GPTConfig                         # noqa: E402


def load(run_dir, device):
    ckpt = torch.load(os.path.join(run_dir, 'ckpt.pt'), map_location=device, weights_only=False)
    model = GPT(GPTConfig(**ckpt['model_args']))
    model.load_state_dict({k[len('_orig_mod.'):] if k.startswith('_orig_mod.') else k: v
                           for k, v in ckpt['model'].items()})
    return model.eval().to(device), ckpt


def switch_off(model):
    """ α_t <- 0: the memory returns its input. Nothing else in the model changes.
    WITHDRAWN as a test by the owner on 01.10: a zero output shifts the residual distribution
    (recall 0.0, below chance; invalid answers). Kept for the record of that run. """
    model.memory.forward = lambda h, idx, it=0: h


def mean_out(model, sizes):
    """ Mean ablation (owner's decision of 01.10): the memory's contribution α·v at every
    position is replaced by its mean over the batch AT THE SAME POSITION. A batch of one row is
    left as it is (its mean is itself) -- `sizes` collects batch sizes so that share is reported. """
    orig = model.memory.forward

    def fwd(h, idx, it=0):
        m = orig(h, idx, it) - h
        sizes.append(m.shape[0])
        return h + m.mean(0, keepdim=True).expand_as(m)
    model.memory.forward = fwd


def measure(model, data_dir, bits, rows, tok, device, batch):
    rep = bits.evaluate(model, indices=bits.population)
    out = {'recall': min(rep['acc_by_attr'].values()), 'acc_by_attr': rep['acc_by_attr'],
           'bits_per_person': rep.get('bits_per_person')}
    for name, rs in rows.items():
        r = compose.evaluate(model, rs, tok, device, batch)
        out[name] = {'kappa': 2 * r['choice_accuracy'] - 1, 'facts': r['facts_accuracy'],
                     'unparsed': r['unparsed_rate'], 'n': r['n']}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--data', required=True)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--limit', type=int, default=0, help='pairs per set; 0 = all 5000')
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--mode', choices=['zero', 'mean'], default='zero')
    a = ap.parse_args(argv)
    if a.mode == 'mean':
        return main_mean(a)

    model, ckpt = load(a.run_dir, a.device)
    assert model.memory is not None, 'no memory in this model'
    bios = BiosData(a.data, block_size=model.config.block_size)
    bio_path = os.path.join(a.data, 'bio_only.npy')
    bits = BitsEvaluator(bios, device=a.device,
                         population=np.load(bio_path).tolist() if os.path.exists(bio_path) else None)
    tok = BPETokenizer.load(path_in(a.data))
    rows = {}
    for s in ('eval_pairs', 'eval_qa'):
        rs = [json.loads(l) for l in open(os.path.join(a.data, f'{s}.jsonl'))]
        rows[s] = rs[:a.limit] if a.limit else rs

    out = {'run': os.path.basename(os.path.normpath(a.run_dir)), 'at_iter': ckpt.get('iter_num'),
           'T': model.config.loop_iters, 'limit': a.limit or None,
           'evaluator_sha': compose.evaluator_sha()}
    out['with_memory'] = measure(model, a.data, bits, rows, tok, a.device, a.batch_size)
    switch_off(model)
    out['memory_off'] = measure(model, a.data, bits, rows, tok, a.device, a.batch_size)

    path = os.path.join(a.run_dir, 'ablate_memory.json')
    with open(path + '.tmp', 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    os.replace(path + '.tmp', path)
    for k in ('with_memory', 'memory_off'):
        m = out[k]
        print(f"{out['run']} {k:>11}: recall {100 * m['recall']:5.1f} %, "
              f"κ bio-only {100 * m['eval_pairs']['kappa']:6.1f} %, "
              f"κ QA {100 * m['eval_qa']['kappa']:6.1f} %, "
              f"факты bio-only {100 * m['eval_pairs']['facts']:5.1f} %")
    return 0


def main_mean(a):
    """ Two slices separately (01.10): (i) biography contexts -> recall of bio-only people;
    (ii) questions -> κ of QA people, with the share of unparsed answers. """
    model, ckpt = load(a.run_dir, a.device)
    assert model.memory is not None, 'no memory in this model'
    bios = BiosData(a.data, block_size=model.config.block_size)
    bio_path = os.path.join(a.data, 'bio_only.npy')
    bits = BitsEvaluator(bios, device=a.device,
                         population=np.load(bio_path).tolist() if os.path.exists(bio_path) else None)
    tok = BPETokenizer.load(path_in(a.data))
    qa = [json.loads(l) for l in open(os.path.join(a.data, 'eval_qa.jsonl'))]
    qa = qa[:a.limit] if a.limit else qa
    out = {'run': os.path.basename(os.path.normpath(a.run_dir)), 'at_iter': ckpt.get('iter_num'),
           'T': model.config.loop_iters, 'mode': 'mean over batch at the same position',
           'evaluator_sha': compose.evaluator_sha()}
    prev = os.path.join(a.run_dir, 'ablate_memory.json')
    if os.path.exists(prev):                      # the with-memory numbers of the same evaluator
        w = json.load(open(prev))['with_memory']
        out['with_memory'] = {'recall': w['recall'], 'kappa_qa': w['eval_qa']['kappa'],
                              'unparsed_qa': w['eval_qa']['unparsed']}
    sizes = []
    mean_out(model, sizes)
    rep = bits.evaluate(model, indices=bits.population)
    n_bio = len(sizes)
    single_bio = sum(1 for b in sizes if b == 1) / max(1, sum(sizes))
    r = compose.evaluate(model, qa, tok, a.device, a.batch_size)
    single_qa = sum(1 for b in sizes[n_bio:] if b == 1) / max(1, sum(sizes[n_bio:]))
    out['mean_bio'] = {'recall': min(rep['acc_by_attr'].values()), 'acc_by_attr': rep['acc_by_attr'],
                       'bits_per_person': rep.get('bits_per_person'), 'share_in_batch_of_one': single_bio}
    out['mean_qa'] = {'kappa_qa': 2 * r['choice_accuracy'] - 1, 'facts': r['facts_accuracy'],
                      'unparsed': r['unparsed_rate'], 'n': r['n'], 'share_in_batch_of_one': single_qa}
    path = os.path.join(a.run_dir, 'ablate_mean.json')
    with open(path + '.tmp', 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    os.replace(path + '.tmp', path)
    w = out.get('with_memory', {})
    f = lambda x: '—' if x is None else f'{100 * x:5.1f} %'
    print(f"{out['run']}: (i) recall bio-only {f(w.get('recall'))} -> {f(out['mean_bio']['recall'])}; "
          f"(ii) κ QA {f(w.get('kappa_qa'))} -> {f(out['mean_qa']['kappa_qa'])}, "
          f"неразобрано {f(out['mean_qa']['unparsed'])}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
