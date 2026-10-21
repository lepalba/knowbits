"""
Step 4, diagnostic on an index-memory checkpoint (owner, 09.10): does the routing differ between forms INSIDE the name rows? For
person X and attribute a: the attention weights w of the read at the read point of a restricted to X's name rows (the admitted
n-grams inside X's name: full name, first, middle, last, cross-word) -- in the biography and in the second form (the question for
birth_date, birth_city, work_city; a second biography for university, major, employer, the control). cos between the two vectors
per X, mean over the 2 000 bio-only of the section-3.1 probe; next to it the summed w on X's name rows in both forms.

    python eval/route_cos.py out/s4_Iatt_N80k_s1 --data $KNOWBITS_DATA_ROOT/bios/N80000_s1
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

from data.bios.loader import BiosData                     # noqa: E402
from eval import latent_probe as lp                       # noqa: E402
from eval.by_passes import write_atomic                   # noqa: E402
from eval.invariance import load                          # noqa: E402
from eval.knowbits import ATTRS, BitsEvaluator            # noqa: E402
from textindex import NMAX, pack                          # noqa: E402


def name_rows(mem, data, i):
    ids = data.name_ids[i].tolist()
    codes = sorted({pack(ids[s:s + n], data.vocab_size) for s in range(len(ids)) for n in range(1, NMAX + 1)
                    if s + n <= len(ids)})
    c = torch.tensor(codes, dtype=torch.long)
    at = torch.searchsorted(mem.codes.cpu(), c).clamp_max(mem.slots - 1)
    return sorted(set(at[mem.codes.cpu()[at] == c].tolist()))


@torch.no_grad()
def weights_on(model, items, who, rows_of, device, batch=64):
    """ items [(ids, pos)], who [person] -> per item a dict row -> w at pos for the person's name rows """
    mem = model.memory
    mem.trace_full = True
    out = []
    try:
        for s in range(0, len(items), batch):
            ch = items[s:s + batch]
            t = lp.trace_batch(model, [ids for ids, _ in ch], device)[0]
            for k, (_, p) in enumerate(ch):
                r = t['rows'][k].cpu()
                w = t['w'][k, p].cpu()
                want = rows_of[who[s + k]]
                d = {}
                for row in want:
                    sel = (r == row)
                    d[row] = float(w[sel].sum())
                out.append(d)
    finally:
        mem.trace_full = False
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--data', required=True)
    ap.add_argument('--ckpt', default='ckpt.pt')
    ap.add_argument('--persons', type=int, default=2000)
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args(argv)
    model, at = load(os.path.join(a.run_dir, a.ckpt), a.device)
    assert getattr(model.memory, 'key', None) == 'index'
    data = BiosData(a.data)
    people = np.load(os.path.join(a.data, 'bio_only.npy')).tolist()
    ev = BitsEvaluator(data, population=people, subsample=a.persons)
    probe = lp.build(data, ev.subsample)
    who = list(probe['people'])
    rows_of = {i: name_rows(model.memory, data, i) for i in who}
    res = {'ckpt': a.ckpt, 'at_iter': at, 'n_persons': len(who), 'name_rows_per_person': float(np.mean([len(v) for v in rows_of.values()])),
           'by_attr': {}}
    for attr in ATTRS:
        f1 = [(ids, read[attr]) for ids, read, _ in probe['bio']]
        f2, form2 = (probe['q'][attr], 'question') if attr in lp.QUESTION_TYPE else (probe['bio2'][attr], 'bio2')
        w1, w2 = weights_on(model, f1, who, rows_of, a.device), weights_on(model, f2, who, rows_of, a.device)
        cos, m1, m2 = [], [], []
        for i, d1, d2 in zip(who, w1, w2):
            v1 = np.array([d1[r] for r in rows_of[i]])
            v2 = np.array([d2[r] for r in rows_of[i]])
            n = np.linalg.norm(v1) * np.linalg.norm(v2)
            if n > 0:
                cos.append(float(v1 @ v2 / n))
            m1.append(v1.sum())
            m2.append(v2.sum())
        res['by_attr'][attr] = {'form2': form2, 'cos_mean': float(np.mean(cos)), 'cos_median': float(np.median(cos)),
                                'n': len(cos), 'mass_name_rows_bio': float(np.mean(m1)), 'mass_name_rows_form2': float(np.mean(m2))}
        r = res['by_attr'][attr]
        print(f"{attr:<11} {form2:<8} cos {r['cos_mean']:.3f} (медиана {r['cos_median']:.3f}, n {r['n']}); масса на строках имени X: "
              f"био {r['mass_name_rows_bio']:.3f}, форма 2 {r['mass_name_rows_form2']:.3f}", flush=True)
    path = os.path.join(a.run_dir, 'route_cos.json')
    stored = json.load(open(path)) if os.path.exists(path) else {}
    stored[a.ckpt] = res
    write_atomic(path, stored)
    return 0


if __name__ == '__main__':
    sys.exit(main())
