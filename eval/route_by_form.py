"""
Step 4, diagnostic on an index-memory checkpoint (owner, 09.10): the attention mass of the read by class of the rows -- full name /
name parts / values / templates / mixed -- at the read point of every attribute, separately for two forms: the biography and the
question (birth_date, birth_city, work_city) or a second biography with another plan (university, major, employer: the stand has
no questions about them). Probe of section 3.1 (2 000 bio-only people, seed 7). Classes are the generator's (record only).

    python eval/route_by_form.py out/s4_Iatt_N80k_s1 --data $KNOWBITS_DATA_ROOT/bios/N80000_s1

Written atomically to route_by_form.json (one key per checkpoint).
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

GROUPS = {'full_name': [0], 'name_parts': [1, 2, 3, 4], 'values': [5, 6, 7, 8, 9], 'templates': [10], 'mixed': [11]}


@torch.no_grad()
def mass_at(model, items, device, batch=128):
    """ items: [(ids, pos)] -> mean mass per group at pos, the mean number of candidates there, the entropy of w """
    acc = {g: 0.0 for g in GROUPS}
    ncand, ent, n = 0.0, 0.0, 0
    for s in range(0, len(items), batch):
        chunk = items[s:s + batch]
        tr = lp.trace_batch(model, [ids for ids, _ in chunk], device)
        t = tr[0]
        rows = torch.arange(len(chunk))
        pos = torch.tensor([p for _, p in chunk])
        m = t['mass'][rows, pos].float().cpu()                    # (b, C)
        for g, ks in GROUPS.items():
            acc[g] += float(m[:, [k for k in ks if k < m.shape[1]]].sum(1).sum())
        ncand += float(t['n_cand'][rows, pos].float().nansum())
        if 'entropy' in t:
            ent += float(t['entropy'][rows, pos].float().nansum())
        n += len(chunk)
    out = {g: v / n for g, v in acc.items()}
    out.update(n=n, n_cand=ncand / n, entropy=ent / n)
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
    res = {'ckpt': a.ckpt, 'at_iter': at, 'by_attr': {}}
    for attr in ATTRS:
        f1 = [(ids, read[attr]) for ids, read, _ in probe['bio']]
        if attr in lp.QUESTION_TYPE:
            f2, form2 = probe['q'][attr], 'question'
        else:
            f2, form2 = probe['bio2'][attr], 'bio2'
        m1, m2 = mass_at(model, f1, a.device), mass_at(model, f2, a.device)
        diff = {g: m1[g] - m2[g] for g in GROUPS}
        res['by_attr'][attr] = {'form2': form2, 'bio': m1, 'form2_mass': m2, 'diff': diff,
                                'max_abs_diff': max(abs(v) for v in diff.values())}
        f = lambda m: ' '.join(f"{g} {m[g]:.3f}" for g in GROUPS)
        print(f"{attr:<11} био:  {f(m1)} | канд. {m1['n_cand']:.1f}, энтр. {m1['entropy']:.2f}")
        print(f"{'':<11} {form2:<5} {f(m2)} | канд. {m2['n_cand']:.1f}, энтр. {m2['entropy']:.2f}"
              f"   max |Δ| {res['by_attr'][attr]['max_abs_diff']:.3f}", flush=True)
    path = os.path.join(a.run_dir, 'route_by_form.json')
    stored = json.load(open(path)) if os.path.exists(path) else {}
    stored[a.ckpt] = res
    write_atomic(path, stored)
    return 0


if __name__ == '__main__':
    sys.exit(main())
