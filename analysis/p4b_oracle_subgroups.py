"""
Phase 5b, arm M-rec-wiki-oracle (owner 11.11): the subgroups of the κ-real@64 queries of stand 4b -- a post-processing of the per-query
outcomes of analysis/p4b_eval.py --per-query (the evaluator unchanged); no GPU.

    subgroups   by the full label of the query's entity (analysis/p4b_entity_admission.py --per-entity): (i) its code in the built index
                (index_r1.npz); (ii) not in the index, added by the oracle, the label key in the articles (df >= 1; df = 1 apart);
                (iii) the key not in the articles (df = 0) or no key (> 3 words / a word outside the lexicon) -- the test entities, and QA
                entities whose key is in neither; (iv) QA entities: df = 0 in the articles, the label key in their QA documents
    buckets     the evaluator's: N_fact of the pair (entity, attribute), merged (bins.json) -- as in the per-query records
    κ-real@64   per arm on the SAME queries (set, entity, attribute present in every arm): acc = mean win, chance c = mean 1 / candidates,
                κ = (acc − c) / (1 − c); the mean over attributes -- record; differences arm − base with the owner's threshold ±3 pp and,
                for reference, the binomial 95 % interval of the difference of acc in κ units: ±1.96 · √(p₁(1 − p₁) + p₂(1 − p₂)) / √n / (1 − c)
    coverage    the share of (entity, attribute) pairs (scored attributes) with a row of the full label -- built index / oracle -- by the
                evaluator's buckets (record, for the report)
    counters    (with --row-t of the arm and its index / alias) the update counter of the canonical row of the full label at the end: median,
                quartiles per subgroup; the share of the oracle rows (oracle_added) without a single update

    python analysis/p4b_oracle_subgroups.py --build $D/phase4b --per-entity PER.json --arm out/<arm>/p4b_eval_per_query.json
        --base A=out/p4b_A_std/p4b_eval_pq_per_query.json --base Mal=out/p4b_M_std_al/p4b_eval_pq_per_query.json
        [--row-t out/<arm>/row_t.npy --index index_r1_oracle.npz --alias index_alias_oracle.npz] --out subgroups.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

THR = 3.0                                        # the owner's threshold (pp), n = 1 against n = 1 on stand 4b


def subgroup(r):
    """ the subgroup of an entity by its per-entity record """
    if r['code'] is not None and r['in_index']:
        return 'i'
    if r['code'] is not None and r['df_art'] >= 1:
        return 'ii'
    if r['pop'] == 'qa' and r['code'] is not None and r['df_qa'] >= 1:
        return 'iv'
    return 'iii'


def kappa_of(wins, cands):
    if not wins:
        return float('nan'), float('nan'), float('nan')
    acc = float(np.mean(wins))
    c = float(np.mean([1.0 / x for x in cands]))
    return acc, c, (acc - c) / (1 - c)


def table(arm, bases, per):
    """ arm / bases: [per-query records]; -> {(set, bucket, subgroup): {n, kappa per arm, differences, interval}} """
    def key(q):
        return (q['set'], q['entity'], q['attribute'])
    idx = {'arm': {key(q): q for q in arm}} | {b: {key(q): q for q in qs} for b, qs in bases.items()}
    common = set(idx['arm']).intersection(*(set(v) for v in idx.values()))
    cells = {}
    for k in sorted(common):
        q = idx['arm'][k]
        e = q['entity']
        if e not in per:
            continue
        sg = subgroup(per[e])
        ks = [(q['set'], q['bucket'], sg)]
        if sg == 'ii' and per[e]['df_art'] == 1:
            ks.append((q['set'], q['bucket'], 'ii_df1'))
        ks.append((q['set'], q['bucket'], 'all'))
        for kk in ks:
            cell = cells.setdefault(kk, {nm: ([], []) for nm in idx})
            for nm in idx:
                cell[nm][0].append(idx[nm][k]['win'])
                cell[nm][1].append(idx[nm][k]['cands'])
    out = {}
    for kk, cell in cells.items():
        n = len(cell['arm'][0])
        r = {'n': n}
        stats = {nm: kappa_of(*cell[nm]) for nm in cell}
        for nm, (acc, c, kap) in stats.items():
            r[f'kappa_{nm}'] = 100 * kap
        for b in bases:
            p1, c1, k1 = stats['arm']
            p2, c2, k2 = stats[b]
            c = (c1 + c2) / 2
            half = 1.96 * math.sqrt(max(p1 * (1 - p1), 0) + max(p2 * (1 - p2), 0)) / math.sqrt(n) / (1 - c) * 100 if n else float('nan')
            r[f'diff_{b}'] = 100 * (k1 - k2)
            r[f'ci95_{b}'] = half
            r[f'beyond_threshold_{b}'] = abs(100 * (k1 - k2)) > THR
        out['|'.join(kk)] = r
    return out


def mean_over_attributes(arm, bases, per):
    """ the κ per (set, bucket, subgroup) averaged over the attributes (each attribute -- its own κ) """
    by_attr = {}
    for a in sorted({q['attribute'] for q in arm}):
        t = table([q for q in arm if q['attribute'] == a], {b: [q for q in qs if q['attribute'] == a] for b, qs in bases.items()}, per)
        for k, r in t.items():
            by_attr.setdefault(k, []).append(r)
    out = {}
    for k, rs in by_attr.items():
        out[k] = {'n': sum(r['n'] for r in rs), 'attributes': len(rs)}
        for f in rs[0]:
            if f.startswith('kappa_') or f.startswith('diff_'):
                out[k][f] = float(np.nanmean([r[f] for r in rs]))
    return out


def coverage(build, per):
    """ the share of (entity, scored attribute) pairs with a full-label row (built index / oracle) by the evaluator's merged buckets """
    from data.phase4b.counts import bucket
    from data.phase4b.wikidata import ATTRS_4B
    fm = pickle.load(open(os.path.join(build, 'forms.pkl'), 'rb'))
    cnt = pickle.load(open(os.path.join(build, 'counts.pkl'), 'rb'))
    bins = os.path.join(build, 'bins.json')
    merge = json.load(open(bins))['name'] if os.path.exists(bins) else {}
    out = {}
    for e, r in per.items():
        for a in ATTRS_4B:
            if fm['scored'].get(e, {}).get(a) is None:
                continue
            b = bucket(cnt.n_fact.get((e, a), 0))
            b = merge.get(b, b)
            cell = out.setdefault(f"{r['pop']}|{b}", {'pairs': 0, 'index': 0, 'oracle': 0, 'no_key': 0})
            cell['pairs'] += 1
            cell['index'] += bool(r['code'] is not None and r['in_index'])
            cell['oracle'] += r['code'] is not None
            cell['no_key'] += r['code'] is None
    for cell in out.values():
        for f in ('index', 'oracle', 'no_key'):
            cell[f + '_share'] = cell[f] / max(1, cell['pairs'])
    return out


def counters(per, row_t, mix, index, alias):
    """ the update counter of the canonical row of every entity's full label -> per subgroup: median and quartiles; oracle rows without an update """
    z = np.load(os.path.join(mix, index))
    codes = z['codes']
    remap = np.load(os.path.join(mix, alias))['remap'] if alias else np.arange(len(codes))
    t = np.load(row_t)
    assert len(t) == len(codes), 'row_t.npy belongs to another index'
    groups = {}
    for e, r in per.items():
        c = r['code']
        if c is None:
            continue
        i = int(np.searchsorted(codes, c))
        if i >= len(codes) or codes[i] != c:
            continue
        sg = subgroup(r)
        v = int(t[remap[i]])
        for g in (f"{r['pop']}|{sg}", f"{r['pop']}|all") + ((f"{r['pop']}|ii_df1",) if sg == 'ii' and r['df_art'] == 1 else ()):
            groups.setdefault(g, []).append(v)
    out = {g: {'n': len(v), 'median': float(np.median(v)), 'q25': float(np.percentile(v, 25)), 'q75': float(np.percentile(v, 75)),
               'zero_share': float(np.mean(np.array(v) == 0))} for g, v in groups.items()}
    if 'oracle_added' in z.files:
        oa = np.flatnonzero(z['oracle_added'])
        out['oracle_rows'] = {'n': int(len(oa)), 'without_update': int((t[remap[oa]] == 0).sum()),
                              'without_update_share': float((t[remap[oa]] == 0).mean()) if len(oa) else float('nan')}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', required=True)
    ap.add_argument('--per-entity', required=True)
    ap.add_argument('--arm', required=True, help='the arm\'s p4b_eval_per_query.json')
    ap.add_argument('--base', action='append', default=[], help='NAME=path of a base\'s per-query json')
    ap.add_argument('--row-t', default='')
    ap.add_argument('--index', default='index_r1_oracle.npz')
    ap.add_argument('--alias', default='index_alias_oracle.npz')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    per = json.load(open(a.per_entity))['entities']
    arm = json.load(open(a.arm))['queries']
    bases = {}
    for s in a.base:
        nm, p = s.split('=', 1)
        bases[nm] = json.load(open(p))['queries']
    res = {'threshold_pp': THR, 'pooled': table(arm, bases, per), 'mean_over_attributes': mean_over_attributes(arm, bases, per),
           'coverage': coverage(a.build, per)}
    if a.row_t:
        res['counters'] = counters(per, a.row_t, os.path.join(a.build, 'mix'), a.index, a.alias)
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps({k: v for k, v in res['mean_over_attributes'].items() if k.split('|')[0] == 'test/n_fact'}, ensure_ascii=False)[:2000])
    return 0


if __name__ == '__main__':
    sys.exit(main())
