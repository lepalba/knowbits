"""
Row swap on biographies (owner's decision of 05.10, phase 3.5, arms C and C′): does the fact come
from the memory row or from the text?

For 2000 bio-only people X (the recall subsample, seed 7) and every attribute a, X's full biography
(the probe biography of section 3.1: plan seeded by (1, X)) is cut at the read point of a -- the next
token would be the first token of a's value -- and continued greedily while the memory reads the row
of Y instead of X's at every position that has an address. Y is the partner of the address-swap test
(random bio-only person != X with a name of the same token length, seed 1). Each continuation is
classified like there: `row` (Y's value), `text` (X's value), `other` (a third person's value),
`invalid`; pairs where X and Y share the value are counted apart (`same`).

"Bits through the memory" = bits(C) × share `row` / d_v, bits(C) the bits per person of the
phase-0 estimator at the checkpoint's iteration (bits.jsonl). Next to it, for the record: the same
without the name bits, and per attribute, Σ_a bits_a × share_a / d_v.

    python eval/swap_row_bio.py out/p35_C_N80k_s1 --data $KNOWBITS_DATA_ROOT/bios/N80000_s1 \\
        --ckpt ckpt_iter28000.pt

Written atomically to swap_row_bio.json (one key per checkpoint) in the run directory.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.bios.loader import BiosData                    # noqa: E402
from eval import latent_probe as lp                      # noqa: E402
from eval.by_passes import write_atomic                  # noqa: E402
from eval.invariance import load                         # noqa: E402
from eval.knowbits import ATTRS, BitsEvaluator           # noqa: E402
from eval.swap_address import KINDS, classify, partners  # noqa: E402


class RowSwap:
    """ Context manager: while active, every addressed position of row r of the batch reads the
    memory row `ys[r]`. """

    def __init__(self, mem):
        self.mem, self.ys = mem, None

    def __enter__(self):
        orig = self.mem.person_rows

        def person_rows(idx):
            ids, valid = orig(idx)
            if self.ys is None:
                return ids, valid
            return self.ys.to(ids.device)[:, None].expand_as(ids), valid
        self.mem.person_rows = person_rows
        return self

    def __exit__(self, *exc):
        del self.mem.person_rows


@torch.no_grad()
def greedy_rows(model, swap, prompts, ys, n_new, device):
    """ prompts of one length; ys -- the row each prompt reads. -> new tokens per prompt """
    x = torch.tensor(prompts, dtype=torch.long, device=device)
    swap.ys = torch.tensor(ys, dtype=torch.long)
    width = x.shape[1]
    for _ in range(n_new):
        logits, _ = model(x)
        x = torch.cat([x, logits[:, -1, :].argmax(-1, keepdim=True)], dim=1)
    swap.ys = None
    return x[:, width:].tolist()


def run(model, data, xs, pairs, device, batch_size, max_len):
    values = {a: {p.values[a] for p in data.people} for a in ATTRS}
    out = {}
    with RowSwap(model.memory) as swap:
        for a in ATTRS:
            c = dict.fromkeys(('row', 'text', 'other', 'invalid'), 0) | {'same': 0, 'same_hit': 0}
            by_len = {}
            for i in xs:
                ids, read, _ = lp.bio(data, i, lp.plan_of(i, 1))
                by_len.setdefault(read[a] + 1, []).append((i, ids[:read[a] + 1]))
            for _, group in sorted(by_len.items()):
                for s in range(0, len(group), batch_size):
                    chunk = group[s:s + batch_size]
                    gen = greedy_rows(model, swap, [p for _, p in chunk],
                                      [pairs[i] for i, _ in chunk], max_len[a] + 1, device)
                    for (i, _), g in zip(chunk, gen):
                        text = data.tok.decode(g).split('.')[0].strip()
                        vx, vy = data.people[i].values[a], data.people[pairs[i]].values[a]
                        if vx == vy:
                            c['same'] += 1
                            c['same_hit'] += text == vx
                        else:
                            k = classify(text, vx, vy, values[a])
                            c['row' if k == 'addr' else k] += 1
            out[a] = c
    return out


def shares(c):
    n = sum(c[k] for k in ('row', 'text', 'other', 'invalid'))
    return {k: c[k] / n for k in ('row', 'text', 'other', 'invalid')} | {'n': n}


def bits_at(run_dir, at_iter):
    """ The bits.jsonl record at (or nearest before) the checkpoint's iteration. """
    recs = [json.loads(l) for l in open(os.path.join(run_dir, 'bits.jsonl')) if l.strip()]
    rec = max((r for r in recs if r['iter'] <= at_iter + 1), key=lambda r: r['iter'])
    n = rec['n_persons']
    return {'iter': rec['iter'], 'full': bool(rec.get('full')), 'n_persons': n,
            'per_person': rec['bits_per_person'], 'name': rec['bits_name'] / n,
            'by_attr': {a: v / n for a, v in rec['bits_by_attr'].items()}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--data', required=True)
    ap.add_argument('--ckpt', default='ckpt.pt')
    ap.add_argument('--persons', type=int, default=2000)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--seed', type=int, default=1, help='choice of Y')
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args(argv)

    t0 = time.time()
    model, at = load(os.path.join(a.run_dir, a.ckpt), a.device)
    assert getattr(model.memory, 'key', None) == 'person', 'arms C, C′ only'
    data = BiosData(a.data, block_size=model.config.block_size)
    people = np.load(os.path.join(a.data, 'bio_only.npy')).tolist()
    ev = BitsEvaluator(data, population=people, subsample=a.persons)
    pairs = partners(data.name_ids, ev.subsample, ev.population, a.seed)
    xs = sorted(pairs)
    counts = run(model, data, xs, pairs, a.device, a.batch_size, ev.max_value_len)
    total = {k: sum(c[k] for c in counts.values()) for k in counts[ATTRS[0]]}
    by_attr = {k: shares(c) | {'same': c['same'], 'same_hit': c['same_hit']}
               for k, c in counts.items()}
    allv = shares(total)
    dv = model.memory.dv
    b = bits_at(a.run_dir, at)
    res = {'ckpt': a.ckpt, 'at_iter': at, 'n_persons': len(xs),
           'n_no_partner': len(ev.subsample) - len(xs), 'y_seed': a.seed,
           'all': allv | {'same': total['same'], 'same_hit': total['same_hit']},
           'by_attr': by_attr, 'bits': b,
           'bits_through_memory': b['per_person'] * allv['row'] / dv,
           'bits_through_memory_no_name': (b['per_person'] - b['name']) * allv['row'] / dv,
           'bits_through_memory_by_attr': sum(b['by_attr'][k] * by_attr[k]['row']
                                              for k in ATTRS) / dv,
           'seconds': round(time.time() - t0, 1)}
    path = os.path.join(a.run_dir, 'swap_row_bio.json')
    stored = json.load(open(path)) if os.path.exists(path) else {}
    stored[a.ckpt] = res
    write_atomic(path, stored)
    run_name = os.path.basename(os.path.normpath(a.run_dir))
    for k in ATTRS:
        m = by_attr[k]
        print(f"   {k:<12} строка {100 * m['row']:5.1f}  текст {100 * m['text']:5.1f}  "
              f"иное {100 * m['other']:5.1f}  невал. {100 * m['invalid']:5.1f}  (n {m['n']}, совпад. {m['same']})")
    print(f"{run_name} {a.ckpt} (iter {at}): строка {100 * allv['row']:.1f} %, текст "
          f"{100 * allv['text']:.1f} %; бит через память {res['bits_through_memory']:.3f} "
          f"(без имени {res['bits_through_memory_no_name']:.3f}, по атрибутам "
          f"{res['bits_through_memory_by_attr']:.3f}) [{res['seconds']} с]")
    return 0


if __name__ == '__main__':
    sys.exit(main())
