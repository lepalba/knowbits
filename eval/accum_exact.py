"""
Step 5 (owner, 10.10): the old people PERSON BY PERSON, base checkpoint (I-sum s1) against the accumulated one, the same code.

Per old bio-only person:
  rows      -- a checksum of the person's rows (every admitted n-gram of the name and of the six values) in both tables,
               old rows mapped by their codes: equal or not;
  metrics   -- the NLL of each of the six canonical values (phase-0 prompts) and the greedy continuation of each: bitwise equal
               or not; correct attributes (0..6) under both checkpoints.
Per held-out pair (the old eval_pairs and eval_qa): the greedy answer, bitwise equal or not; correctness (person choice).

Groups (owner): 'namesake' -- the person's full-name row is a row of a new person's name too (namesakes of the new homonyms);
'cross' -- some cross-word name row of the person occurs in the new documents (not 'namesake'); 'common' -- neither: only shared
rows (name parts, values, templates) occur there. 5a: every old person must be identical (rows and metrics) -- anything else is a
defect of the implementation: exit code 3. 5b: identical counts per group and the distribution of the losses. Both: an old row that changed although no new document touches it
is a defect (exit code 3).

    python eval/accum_exact.py out/s5a_acc_Isum_N80k_s1 --base out/s4_Isum_N80k_s1 --old-data $D/bios/N80000_s1 \
        --new-data $D/bios/N80000_s1_acc20k_p2h --variant a

Written atomically to accum_exact.json in the run directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.bios.generate import ATTRS                                   # noqa: E402
from eval.accum_check import load_model, strip                        # noqa: E402
from eval.accum_groups import _cross, _grams                           # noqa: E402
from eval.by_passes import write_atomic                                # noqa: E402
from textindex import NMAX, pack                                       # noqa: E402


def person_rows(data, i, codes_set):
    tok, V = data.tok, data.vocab_size
    p = data.people[i]
    ids = tok.encode_chunk(' ' + p.name)
    name = _grams(ids, V) & codes_set
    vals = set()
    for a in ATTRS:
        vals |= _grams(tok.encode_chunk(' ' + p.values[a]), V) & codes_set
    full = pack(ids, V) if len(ids) <= NMAX else None
    return ids, name, vals, (_cross(tok, ids, V) & codes_set), full


def checksum(table, rows_idx):
    t = table[torch.as_tensor(sorted(rows_idx), dtype=torch.long)].contiguous().cpu()
    return hashlib.sha1(t.view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32).numpy().tobytes()).hexdigest()


@torch.no_grad()
def per_person(model, ev, idx):
    """ -> nll (n, 6) float64 and greedy outputs [[ids] * 6] and correct (n, 6) bool """
    nll = np.zeros((len(idx), len(ATTRS)))
    gen, ok = [[None] * len(ATTRS) for _ in idx], np.zeros((len(idx), len(ATTRS)), dtype=bool)
    for k, a in enumerate(ATTRS):
        nll[:, k] = ev._nll(model, [(ev.prompt(i, a), ev.value_ids[a][i]) for i in idx])
        outs = ev._greedy(model, [ev.prompt(i, a) for i in idx], ev.max_value_len[a] + 1)
        for r, (i, o) in enumerate(zip(idx, outs)):
            gen[r][k] = o
            ok[r, k] = ev.data.tok.decode(o).split('.')[0].strip() == ev.data.people[i].values[a]
    return nll, gen, ok


@torch.no_grad()
def per_pair(model, rows, tok, device):
    from eval.compose import greedy, person_choice, split_answer
    budget = int(max(len(tok.encode_chunk(r['a'])) for r in rows) * 1.5)
    outs, _ = greedy(model, [[tok.eot_id] + tok.encode_chunk(r['q']) for r in rows], tok, budget, device, 32, None)
    ok = [person_choice(r['type'], split_answer(tok.decode(o))[1], split_answer(r['a'])[1]) for r, o in zip(rows, outs)]
    return [list(o) for o in outs], np.array(ok)


def dist(x):
    x = np.asarray(x, dtype=float)
    if not len(x):
        return None
    return {'n': int(len(x)), 'mean': float(x.mean()), 'median': float(np.median(x)), 'p95': float(np.quantile(x, 0.95)),
            'p99': float(np.quantile(x, 0.99)), 'max': float(x.max()), 'share_pos': float((x > 0).mean())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--base', required=True)
    ap.add_argument('--old-data', required=True)
    ap.add_argument('--new-data', required=True)
    ap.add_argument('--variant', choices=('a', 'b'), required=True)
    ap.add_argument('--index', default='index_acc_s1')
    ap.add_argument('--limit', type=int, default=0, help='people and pairs (smoke only)')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args(argv)
    from data.bios.loader import BiosData
    from eval.knowbits import BitsEvaluator
    old, new = BiosData(a.old_data), BiosData(a.new_data)
    z = np.load(os.path.join(a.new_data, a.index + '.npz'))
    codes, is_new = z['codes'], z['is_new']
    old_codes = codes[~is_new]
    touched = set(np.intersect1d(old_codes, np.load(os.path.join(a.new_data, a.index + '_df.npz'))['codes']).tolist())
    new_full = {pack(new.tok.encode_chunk(' ' + p.name), new.vocab_size) for p in new.people}
    acc, ck_acc = load_model(os.path.join(a.run_dir, 'ckpt.pt'), a.device)
    base, ck_base = load_model(os.path.join(a.base, 'ckpt.pt'), a.device)
    tb, ta = strip(ck_base['model'])['memory.table'], strip(ck_acc['model'])['memory.table']
    bpos = {int(c): k for k, c in enumerate(strip(ck_base['model'])['memory.codes'].tolist())}
    apos = {int(c): k for k, c in enumerate(strip(ck_acc['model'])['memory.codes'].tolist())}
    oset = set(old_codes.tolist())
    # row level (owner, 10.10): an old row may change only if the new documents touch it; any other change -- defect (code 3)
    oc = np.array(sorted(oset))
    rb = tb[torch.as_tensor([bpos[int(c)] for c in oc])]
    ra = ta[torch.as_tensor([apos[int(c)] for c in oc])]
    changed = (rb != ra).any(-1).numpy()
    tmask = np.isin(oc, np.array(sorted(touched)))
    rows_level = {'old_rows': int(len(oc)), 'touched': int(tmask.sum()), 'changed': int(changed.sum()),
                  'changed_touched': int((changed & tmask).sum()), 'changed_untouched': int((changed & ~tmask).sum())}
    bio = np.load(os.path.join(a.old_data, 'bio_only.npy')).tolist()
    if a.limit:
        bio = bio[:a.limit]
    group, rows_eq = [], []
    for i in bio:
        _, name, vals, cross, full = person_rows(old, i, oset)
        r = name | vals
        rows_eq.append(checksum(tb, [bpos[c] for c in r]) == checksum(ta, [apos[c] for c in r]))
        group.append('namesake' if full is not None and full in new_full else
                     'cross' if cross & touched else 'common')
    group, rows_eq = np.array(group), np.array(rows_eq)
    ev = BitsEvaluator(old, device=a.device, population=bio)
    nb, gb, okb = per_person(base, ev, bio)
    na, ga, oka = per_person(acc, ev, bio)
    met_eq = np.array([(nb[r] == na[r]).all() and gb[r] == ga[r] for r in range(len(bio))])
    pairs = {}
    member = {i: g for i, g in zip(bio, group)}
    for name in ('eval_pairs', 'eval_qa'):
        rows = [json.loads(l) for l in open(os.path.join(a.old_data, f'{name}.jsonl'))]
        if a.limit:
            rows = rows[:a.limit]
        ob, cb = per_pair(base, rows, old.tok, a.device)
        oa, ca = per_pair(acc, rows, old.tok, a.device)
        eq = np.array([x == y for x, y in zip(ob, oa)])
        gs = [{member.get(r['i'], 'qa'), member.get(r['j'], 'qa')} for r in rows]
        by = {}
        for g in ('namesake', 'cross', 'common', 'qa'):
            sel = np.array([g in s for s in gs])
            by[g] = {'n': int(sel.sum()), 'identical': int(eq[sel].sum()),
                     'kappa_base': None if not sel.any() else float(2 * cb[sel].mean() - 1),
                     'kappa_acc': None if not sel.any() else float(2 * ca[sel].mean() - 1)}
        pairs[name] = {'n': len(rows), 'identical': int(eq.sum()), 'kappa_base': float(2 * cb.mean() - 1),
                       'kappa_acc': float(2 * ca.mean() - 1), 'by_group': by}
    res = {'run': os.path.basename(os.path.normpath(a.run_dir)), 'variant': a.variant, 'n_people': len(bio),
           'rows_level': rows_level,
           'people_identical_rows': int(rows_eq.sum()), 'people_identical_metrics': int(met_eq.sum()), 'groups': {},
           'pairs': pairs}
    for g in ('namesake', 'cross', 'common'):
        sel = group == g
        res['groups'][g] = {
            'n': int(sel.sum()), 'identical_rows': int(rows_eq[sel].sum()), 'identical_metrics': int(met_eq[sel].sum()),
            'recall_base': None if not sel.any() else float(okb[sel].mean()),
            'recall_acc': None if not sel.any() else float(oka[sel].mean()),
            'attrs_lost': dist(okb[sel].sum(1) - oka[sel].sum(1)),
            'nll_increase': dist(na[sel].sum(1) - nb[sel].sum(1)),
            'people': [int(i) for i in np.array(bio)[sel]] if g == 'namesake' else None}
    defect_a = a.variant == 'a' and (res['people_identical_rows'] < len(bio) or res['people_identical_metrics'] < len(bio)
                                     or any(p['identical'] < p['n'] for p in pairs.values()) or rows_level['changed'] > 0)
    defect = defect_a or rows_level['changed_untouched'] > 0
    res['defect'] = bool(defect)
    write_atomic(os.path.join(a.run_dir, 'accum_exact.json'), res)
    print(f"{res['run']} ({a.variant}): старых bio-only {len(bio)}; строки совпали у {res['people_identical_rows']}, метрики "
          f"побитово — у {res['people_identical_metrics']}; пары: " +
          '; '.join(f"{k} {v['identical']}/{v['n']} совпали, κ {100 * v['kappa_base']:.2f} -> {100 * v['kappa_acc']:.2f}"
                    for k, v in pairs.items()))
    rl = rows_level
    print(f"   строки: старых {rl['old_rows']:,}, тронуто документами новых {rl['touched']:,}; изменилось {rl['changed']:,} "
          f"(тронутых {rl['changed_touched']:,}, НЕТРОНУТЫХ {rl['changed_untouched']:,})")
    for g, r in res['groups'].items():
        if not r['n']:
            print(f"   {g}: 0")
            continue
        al, nl = r['attrs_lost'], r['nll_increase']
        print(f"   {g}: {r['n']} чел.; строки = {r['identical_rows']}, метрики = {r['identical_metrics']}; recall "
              f"{100 * r['recall_base']:.2f} -> {100 * r['recall_acc']:.2f}; потеряно атрибутов: медиана {al['median']:.0f}, "
              f"p95 {al['p95']:.0f}, max {al['max']:.0f}, доля с потерей {100 * al['share_pos']:.2f} %; рост NLL: медиана "
              f"{nl['median']:.4f}, p95 {nl['p95']:.4f}, p99 {nl['p99']:.4f}, max {nl['max']:.4f}; κ пар с подгруппой "
              + '; '.join(f"{k} {100 * v['by_group'][g]['kappa_base']:.2f} -> {100 * v['by_group'][g]['kappa_acc']:.2f} "
                          f"(n {v['by_group'][g]['n']})" for k, v in pairs.items() if v['by_group'][g]['n']))
    if defect:
        print("!! ДЕФЕКТ: " + ("в 5a старые люди должны совпадать побитово (строки и метрики)" if defect_a else
                               "изменились старые строки, не тронутые документами новых"))
        return 3
    return 0


if __name__ == '__main__':
    sys.exit(main())
