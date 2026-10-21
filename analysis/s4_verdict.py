"""
Step 4: the verdict at n = 3 by the revision rule (the REVISION_REPORT notes (not in this repository) section 2): two arms differ when |mean_1 − mean_2| >
max(2·sd_pooled·√(1/n1 + 1/n2), 1 pp); the knowledge gate is recall (worst attribute) >= 0.90 on every seed. Read on κ bio-only
(the axis of the step) and, next to it, κ QA and κ by T.

    python analysis/s4_verdict.py --a results/s4_Isum_N80k_s{1,2,3}.json --b results/p35_C_N80k_s{1,2,3}.json
"""

from __future__ import annotations

import argparse
import json
import math


def pooled_threshold(a, b):
    n1, n2 = len(a), len(b)
    m1, m2 = sum(a) / n1, sum(b) / n2
    v1 = sum((x - m1) ** 2 for x in a) / (n1 - 1)
    v2 = sum((x - m2) ** 2 for x in b) / (n2 - 1)
    sd = math.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    thr = max(2 * sd * math.sqrt(1 / n1 + 1 / n2), 0.01)
    return {'mean_a': m1, 'mean_b': m2, 'diff': m1 - m2, 'sd_a': math.sqrt(v1), 'sd_b': math.sqrt(v2), 'sd_pooled': sd,
            'threshold': thr, 'verdict': 'в пределах порога' if abs(m1 - m2) <= thr else ('a выше' if m1 > m2 else 'a ниже')}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', nargs='+', required=True)
    ap.add_argument('--b', nargs='+', required=True)
    a = ap.parse_args(argv)
    A = [json.load(open(p)) for p in a.a]
    B = [json.load(open(p)) for p in a.b]
    out = {'a': [r['run'] for r in A], 'b': [r['run'] for r in B]}
    for key in ('kappa', 'kappa_qa', 'recall', 'recall_mean'):
        out[key] = {'a': [r[key] for r in A], 'b': [r[key] for r in B], **pooled_threshold([r[key] for r in A],
                                                                                          [r[key] for r in B])}
    for T in ('1', '2', '3', '4'):
        xa = [r['kappa_by_T'][T] for r in A if r.get('kappa_by_T')]
        xb = [r['kappa_by_T'][T] for r in B if r.get('kappa_by_T')]
        if len(xa) >= 2 and len(xb) >= 2:
            out[f'kappa_T{T}'] = {'a': xa, 'b': xb, **pooled_threshold(xa, xb)}
    out['gate_a'] = all(r['recall'] >= 0.90 for r in A)
    out['gate_b'] = all(r['recall'] >= 0.90 for r in B)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == '__main__':
    main()
