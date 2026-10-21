"""
Phase 4b, diagnostic (д) of the owner (17.10): N_fact_causal -- documents where the value starts within 128 tokens AFTER the end of a
mention of any form of the entity (the window in which the entity's row reads; data/phase4b/counts.doc_counts, stage `causal`) -- against
the old N_fact (both directions). Test entities, per attribute: the distribution of causal buckets, the cross table old bucket × causal
bucket, the median causal in the old "4+"; the gap M − A of κ-real@64 by causal bucket from the per-query results of (г) (strata.json:
the same queries for both arms; the queries were drawn per (old bucket, stratum), so a causal bucket mixes them -- n is recorded).

    python analysis/p4b_causal.py --build $D/phase4b --strata out/p4b_M_std_al/strata.json
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.phase4b.counts import BUCKETS, bucket                                   # noqa: E402
from data.phase4b.wikidata import ATTRS_4B                                        # noqa: E402

NAMES = ['0'] + [bucket(lo) for lo, _ in BUCKETS]
OLD = {'1': '1', '2-3': '2-3', '4-10': '4+', '11-30': '4+', '31-100': '4+', '>100': '4+', '0': '0'}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', required=True)
    ap.add_argument('--strata', default=None)
    a = ap.parse_args(argv)
    fm = pickle.load(open(os.path.join(a.build, 'forms.pkl'), 'rb'))
    cc = pickle.load(open(os.path.join(a.build, 'counts_causal.pkl'), 'rb'))
    sp = json.load(open(os.path.join(a.build, 'split.json')))
    nf, ncz = cc['n_fact'], cc['n_fact_causal']
    out = {'by_attr': {}}
    for x in ATTRS_4B:
        es = [e for e in sp['test'] if fm['scored'][e][x] is not None]
        old = [OLD[bucket(nf.get((e, x), 0))] for e in es]
        cz = [ncz.get((e, x), 0) for e in es]
        cross = Counter((o, bucket(z)) for o, z in zip(old, cz))
        out['by_attr'][x] = {'causal_distribution': dict(Counter(bucket(z) for z in cz)),
                             'cross_old_x_causal': {o: {b: cross.get((o, b), 0) for b in NAMES} for o in ('1', '2-3', '4+')},
                             'median_causal_in_old_4plus': float(np.median([z for o, z in zip(old, cz) if o == '4+'] or [np.nan])),
                             'median_causal_by_old': {o: float(np.median([z for oo, z in zip(old, cz) if oo == o] or [np.nan])) for o in ('1', '2-3', '4+')}}
        print(f"{x}: медиана causal в старой «4+» — {out['by_attr'][x]['median_causal_in_old_4plus']}; по старым корзинам "
              f"{out['by_attr'][x]['median_causal_by_old']}", flush=True)
    if a.strata:
        st = json.load(open(a.strata))
        gap = {}
        for key, v in st['cells'].items():
            part, x, _, _ = key.split('|')
            if part != 'test' or not v.get('A', {}).get('n') or not v.get('M', {}).get('n'):
                continue
            wa = dict(zip(v['A']['queries'], v['A']['wins']))
            wm = dict(zip(v['M']['queries'], v['M']['wins']))
            ch = dict(zip(v['A']['queries'], [1 / c for c in v['A']['cands']]))
            for e in set(wa) & set(wm):
                b = bucket(ncz.get((e, x), 0))
                g = gap.setdefault(x, {}).setdefault(b, {'A': [], 'M': [], 'c': []})
                g['A'].append(wa[e])
                g['M'].append(wm[e])
                g['c'].append(ch[e])
        out['gap_by_causal'] = {}
        for x, bs in gap.items():
            for b, g in bs.items():
                c = float(np.mean(g['c']))
                ka, km = (float(np.mean(g['A'])) - c) / (1 - c), (float(np.mean(g['M'])) - c) / (1 - c)
                out['gap_by_causal'].setdefault(x, {})[b] = {'n': len(g['A']), 'kappa_A': ka, 'kappa_M': km, 'gap': km - ka}
        for b in NAMES:
            cells = [out['gap_by_causal'][x][b] for x in out['gap_by_causal'] if b in out['gap_by_causal'][x]]
            if cells:
                print(f"causal {b:>6}: M − A {100 * float(np.mean([c['gap'] for c in cells])):+.2f} п.п. (A {100 * float(np.mean([c['kappa_A'] for c in cells])):.2f}, "
                      f"запросов {sum(c['n'] for c in cells)})", flush=True)
    json.dump(out, open(os.path.join(a.build, 'causal.json'), 'w'), indent=1)
    return 0


if __name__ == '__main__':
    sys.exit(main())
