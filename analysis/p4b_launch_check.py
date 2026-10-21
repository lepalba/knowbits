"""
Phase 4b, the launch conditions of A-std (owner 16.10, item 4 of the day chain) checked by machine:
  1. the κ-real pre-check: monotone in E on both arms (non-decreasing) and the gap M − A at E = 10 >= 20 pp, >= 0 at every E -- owner 16.10: on
     the new measures (out/p4_M_std/kreal_precheck_k64.json): κ-real@64 if it passes, else the greedy extraction if it passes (the main measure
     is recorded), else not met;
  2. buckets -- owner 16.10 (the automatic merge of the spec collapsed the 4b buckets into "1 / 2+"): the scheme 1 / 2-3 / 4+ (4+ = 4-10 ... >100),
     >= 2 000 test entities per attribute in "1" and "2-3" (the gates), >= 1 000 in "4+"; short -> not met (merge_scheme -- the former rule, kept);
  3. the smoke: out/p4b_smoke_{A,Mal}/result.json without NaN in the losses, no DIVERGED, p4b_eval.json of both;
  4. the tables before the numbers (owner 16.10): §5 expectations are committed (7a0c0ce); the tables -- <D>/tables.json exists; its sha256 and
     modification time go into the conditions (the journal later cites the same hash; a different hash is a deviation).
Writes <D>/bins.json (the merged scheme, for analysis/p4b_eval.py) and <OUT>/p4b_A_std_conditions.json; exit 0 -- all four hold.

    python analysis/p4b_launch_check.py --build $D/phase4b --out-root $KNOWBITS_OUT_ROOT
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.phase4b.counts import BUCKETS, bucket                                   # noqa: E402

NAMES = [bucket(lo) for lo, _ in BUCKETS]
MIN_TEST = 2000


def merge_scheme(by_attr, min_test=MIN_TEST):
    """ by_attr {attr: {bucket: {'test': n}}} -> (groups: list of lists of bucket names, ok) """
    groups = [[b] for b in NAMES]

    def short(g):
        return any(sum(by_attr[a][b]['test'] for b in g) < min_test for a in by_attr)
    while len(groups) > 1 and short(groups[-1]):
        last = groups.pop()
        groups[-1] = groups[-1] + last
    return groups, not any(short(g) for g in groups)


def precheck(v):
    """ the verdict of analysis/p4b_kreal_precheck.py --k 64 -> condition 1 (the main measure by the owner's rule of 16.10) """
    main_ = 'k64' if v['k64']['pass'] else 'greedy' if v['greedy']['pass'] else None
    return {'main': main_, 'k64': {x: v['k64'][x] for x in ('monotone_A', 'monotone_M', 'gap_M_minus_A', 'gap_all_ge_0', 'pass')},
            'greedy': {x: v['greedy'][x] for x in ('monotone_A', 'monotone_M', 'gap_M_minus_A', 'gap_all_ge_0', 'pass')},
            'pass': main_ is not None}


OWNER_GROUPS = [['1'], ['2-3'], ['4-10', '11-30', '31-100', '>100']]
OWNER_MIN = [MIN_TEST, MIN_TEST, 1000]


def owner_scheme(by_attr):
    """ owner 16.10: -> (groups, ok) -- 1 / 2-3 / 4+, thresholds 2 000 / 2 000 / 1 000 test entities in every attribute """
    ok = all(sum(by_attr[a][b]['test'] for b in g) >= m for a in by_attr for g, m in zip(OWNER_GROUPS, OWNER_MIN))
    return [list(g) for g in OWNER_GROUPS], ok


def write_bins(build, groups):
    json.dump({'groups': groups, 'name': {b: '+'.join(g) for g in groups for b in g}}, open(os.path.join(build, 'bins.json'), 'w'), indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', required=True)
    ap.add_argument('--out-root', required=True)
    ap.add_argument('--bins-only', action='store_true', help="write <build>/bins.json by the owner's scheme and report condition 2 only")
    a = ap.parse_args(argv)
    if a.bins_only:
        groups, ok = owner_scheme(json.load(open(os.path.join(a.build, 'tables.json')))['by_attr'])
        write_bins(a.build, groups)
        print(json.dumps({'groups': groups, 'pass': ok}), flush=True)
        return 0 if ok else 3
    O = os.path.join(a.out_root, 'out')
    res = {}
    res['precheck'] = precheck(json.load(open(os.path.join(O, 'p4_M_std', 'kreal_precheck_k64.json')))['verdict'])
    tb = json.load(open(os.path.join(a.build, 'tables.json')))
    groups, ok = owner_scheme(tb['by_attr'])
    write_bins(a.build, groups)
    res['buckets'] = {'groups': groups, 'test_by_attr': {x: {'+'.join(g): sum(tb['by_attr'][x][b]['test'] for b in g) for g in groups}
                                                          for x in tb['by_attr']}, 'thresholds': OWNER_MIN, 'pass': ok}
    sm = {}
    for r in ('p4b_smoke_A', 'p4b_smoke_Mal'):
        d = os.path.join(O, r)
        try:
            rj = json.load(open(os.path.join(d, 'result.json')))
            nan = any(isinstance(x, float) and math.isnan(x) for x in rj.get('losses', []))
            sm[r] = {'result': True, 'nan': nan, 'diverged': os.path.exists(os.path.join(d, 'DIVERGED')),
                     'eval': os.path.exists(os.path.join(d, 'p4b_eval.json')), 'val_loss': rj.get('val_loss')}
        except FileNotFoundError:
            sm[r] = {'result': False}
    res['smoke'] = sm | {'pass': all(v.get('result') and not v['nan'] and not v['diverged'] and v['eval'] for v in sm.values())}
    import hashlib
    import time
    tp = os.path.join(a.build, 'tables.json')
    res['journal'] = {'expectations_commit': '7a0c0ce', 'tables': tp, 'tables_sha256': hashlib.sha256(open(tp, 'rb').read()).hexdigest(),
                      'tables_mtime': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(os.path.getmtime(tp))), 'pass': True}
    res['launch'] = all(res[k]['pass'] for k in ('precheck', 'buckets', 'smoke', 'journal'))
    json.dump(res, open(os.path.join(a.out_root, 'p4b_A_std_conditions.json'), 'w'), indent=1)
    print(json.dumps(res, ensure_ascii=False), flush=True)
    return 0 if res['launch'] else 3


if __name__ == '__main__':
    sys.exit(main())
