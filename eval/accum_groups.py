"""
Step 5 (owner, 10.10): recall and κ BY GROUP after the accumulation.

  new people   'homonym'      -- the full name equals a name of the old stand (in 5a every n-gram of such a name is an OLD,
                                 frozen row); 'one_new_row' -- exactly one new row among the name's n-grams (executor, shown
                                 next to it); the rest
  old people   (bio-only of the old stand) 'shares_key' -- at least one of the person's name-part or value rows occurs in the
                                 new documents (it gets a gradient in 5b); 'shares_person_key' -- one of the person's cross-word or
                                 full-name rows occurs in the new documents. Base checkpoint and accumulated one, the same code.

recall -- the phase-0 estimator on the group (worst / mean attribute); κ -- eval/compose.evaluate on the held-out pairs split by
the group of the two people: both in the group / neither / mixed.

    python eval/accum_groups.py out/s5b_acc_Isum_N80k_s1 --base out/s4_Isum_N80k_s1 --old-data $D/bios/N80000_s1 \
        --new-data $D/bios/N80000_s1_acc20k_p2

Written atomically to accum_groups.json in the run directory.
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

from data.bios.generate import ATTRS                                   # noqa: E402
from data.bios.index_build import _word_index                          # noqa: E402
from eval.accum_check import load_model                                # noqa: E402
from eval.by_passes import write_atomic                                # noqa: E402
from textindex import NMAX, pack                                       # noqa: E402


def _grams(ids, V):
    return {pack(ids[s:s + n], V) for s in range(len(ids)) for n in range(1, NMAX + 1) if s + n <= len(ids)}


def _cross(tok, ids, V):
    wi = _word_index(tok, ids)
    return {pack(ids[s:s + n], V) for s in range(len(ids)) for n in range(2, NMAX + 1)
            if s + n <= len(ids) and wi[s] != wi[s + n - 1]}


def old_groups(old, people_idx, old_codes, touched):
    """ per old person: shares_key (a name-part or value row is touched), shares_person_key (a cross-word/full-name row is) """
    tok, V = old.tok, old.vocab_size
    out = {'shares_key': [], 'shares_person_key': []}
    for i in people_idx:
        p = old.people[i]
        ids = tok.encode_chunk(' ' + p.name)
        cross = _cross(tok, ids, V) & old_codes
        parts = (_grams(ids, V) & old_codes) - cross
        vals = set()
        for a in ATTRS:
            vals |= _grams(tok.encode_chunk(' ' + p.values[a]), V) & old_codes
        out['shares_key'].append(bool((parts | vals) & touched))
        out['shares_person_key'].append(bool(cross & touched))
    return {k: np.array(v) for k, v in out.items()}


def new_groups(new, old_names, new_codes):
    tok, V = new.tok, new.vocab_size
    homonym, one = [], []
    for p in new.people:
        homonym.append(p.name in old_names)
        one.append(len(_grams(tok.encode_chunk(' ' + p.name), V) & new_codes) == 1)
    return {'homonym': np.array(homonym), 'one_new_row': np.array(one)}


def recall(model, data, idx, device):
    from eval.knowbits import BitsEvaluator
    if not len(idx):
        return None
    idx = [int(i) for i in idx]
    rep = BitsEvaluator(data, device=device, population=idx).evaluate(model, indices=idx)
    acc = rep['acc_by_attr']
    return {'n': len(idx), 'recall': min(acc.values()), 'recall_mean': sum(acc.values()) / len(acc), 'acc_by_attr': acc}


def kappa_split(model, rows, member, tok, device):
    """ κ on pairs with both people in the group / neither / mixed (member: person index -> bool) """
    from analysis.p3_gate import kappa
    from eval.compose import evaluate
    out = {}
    for name, sel in (('both', lambda a, b: a and b), ('neither', lambda a, b: not a and not b),
                      ('mixed', lambda a, b: a != b)):
        sub = [r for r in rows if sel(bool(member[r['i']]), bool(member[r['j']]))]
        if not sub:
            out[name] = {'n': 0, 'kappa': None}
            continue
        rep = evaluate(model, sub, tok, device, 32)
        out[name] = {'n': len(sub), 'kappa': kappa(rep.get('choice_accuracy', rep['accuracy']))}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--base', required=True)
    ap.add_argument('--old-data', required=True)
    ap.add_argument('--new-data', required=True)
    ap.add_argument('--index', default='index_acc_s1')
    ap.add_argument('--limit', type=int, default=0, help='pairs per set and people per group (smoke only)')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args(argv)
    from data.bios.loader import BiosData
    old, new = BiosData(a.old_data), BiosData(a.new_data)
    z = np.load(os.path.join(a.new_data, a.index + '.npz'))
    codes, is_new = z['codes'], z['is_new']
    new_df = np.load(os.path.join(a.new_data, a.index + '_df.npz'))['codes']
    old_codes = set(codes[~is_new].tolist())
    touched = set(np.intersect1d(codes[~is_new], new_df).tolist())
    bio = np.load(os.path.join(a.old_data, 'bio_only.npy'))
    og = old_groups(old, bio, old_codes, touched)
    ng = new_groups(new, {p.name for p in old.people}, set(codes[is_new].tolist()))
    acc, _ = load_model(os.path.join(a.run_dir, 'ckpt.pt'), a.device)
    base, _ = load_model(os.path.join(a.base, 'ckpt.pt'), a.device)
    old_rows = [json.loads(l) for l in open(os.path.join(a.old_data, 'eval_pairs.jsonl'))]
    new_rows = [json.loads(l) for l in open(os.path.join(a.new_data, 'eval_pairs.jsonl'))]
    if a.limit:
        old_rows, new_rows = old_rows[:a.limit], new_rows[:a.limit]
    lim = (lambda x: x[:a.limit]) if a.limit else (lambda x: x)
    res = {'run': os.path.basename(os.path.normpath(a.run_dir)), 'touched_old_rows': len(touched),
           'old_rows': len(old_codes), 'new': {}, 'old': {}}
    with torch.no_grad():
        for g, m in ng.items():
            res['new'][g] = {'n': int(m.sum()), 'in': recall(acc, new, lim(np.flatnonzero(m)), a.device),
                             'out': recall(acc, new, lim(np.flatnonzero(~m)), a.device),
                             'kappa': kappa_split(acc, new_rows, m, new.tok, a.device)}
        member_all = np.zeros(len(old.people), dtype=bool)
        for g, m in og.items():
            member_all[:] = False
            member_all[bio[m]] = True
            r = {'n_in': int(m.sum()), 'n_out': int((~m).sum())}
            for tag, model in (('base', base), ('acc', acc)):
                r[tag] = {'in': recall(model, old, lim(bio[m]), a.device), 'out': recall(model, old, lim(bio[~m]), a.device),
                          'kappa': kappa_split(model, old_rows, member_all, old.tok, a.device)}
            res['old'][g] = r
    write_atomic(os.path.join(a.run_dir, 'accum_groups.json'), res)
    f = lambda x: '—' if x is None else f'{100 * x:.2f}'
    fr = lambda r: '—' if r is None else f"{f(r['recall'])} / {f(r['recall_mean'])} (n {r['n']})"
    fk = lambda k: ', '.join(f"{n} {f(v['kappa'])} (n {v['n']})" for n, v in k.items())
    for g, r in res['new'].items():
        print(f"новые, {g}: {r['n']} чел.; recall в группе {fr(r['in'])}, вне {fr(r['out'])}; κ {fk(r['kappa'])}")
    for g, r in res['old'].items():
        print(f"старые, {g}: в группе {r['n_in']}, вне {r['n_out']}")
        for tag in ('base', 'acc'):
            print(f"   {tag}: recall в группе {fr(r[tag]['in'])}, вне {fr(r[tag]['out'])}; κ {fk(r[tag]['kappa'])}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
