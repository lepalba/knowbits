"""
The hot-row cache measurement (owner 27.10 / 28.10): M-std-960 for 2 000 steps without and with the cache (train_p4 --stop_after=2000), summarized
as recorded before the measurement -- tokens per second = the median of `tokens_per_s` over the logged steps from 100 on; the hit share =
`cache.hit_rate` of the run; the breakdown of the step = `bus_timing` of result.json (medians over the steps from 100 on). The reference is
A-std (the mean of the medians of s1–s3, Tab. R3). Writes cache_check.json -- what Tab. R8 (§6.3) is built from.

    python analysis/cache_check.py <nocache run dir> <cache run dir> --a-std 102169 --out results/cache_check/cache_check.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics as st
import sys


def arm(run):
    rows = list(csv.DictReader(open(f'{run}/log.csv')))
    r = json.load(open(f'{run}/result.json'))
    tps = [float(x['tokens_per_s']) for x in rows if int(x['step']) >= 100]
    raw = open(f'{run}/log.csv', 'rb').read()
    out = {'steps': r.get('stopped_after'), 'tokens_per_s_median': st.median(tps), 'logged_steps': len(tps), 'cuda_peak_gb': r.get('cuda_peak_gb'),
           'bus_timing': r.get('bus_timing'), 'log_csv': {'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest(), 'rows': len(rows),
                                                            'first': rows[0]['timestamp'], 'last': rows[-1]['timestamp']}}
    if 'cache' in r:
        out['cache'] = r['cache']
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('nocache')
    ap.add_argument('cache')
    ap.add_argument('--a-std', type=float, required=True, help='tokens/s of A-std: the mean of the medians of s1–s3 (Tab. R3)')
    ap.add_argument('--threshold', type=float, default=0.80)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    res = {'a_std_tokens_per_s': a.a_std, 'threshold': a.threshold, 'threshold_tokens_per_s': a.threshold * a.a_std,
           'nocache': arm(a.nocache), 'cache': arm(a.cache)}
    c = res['cache']
    res['verdict'] = {'hit_rate': c['cache']['hit_rate'], 'ratio_to_a_std': c['tokens_per_s_median'] / a.a_std,
                      'ratio_nocache_to_a_std': res['nocache']['tokens_per_s_median'] / a.a_std,
                      'met': c['cache']['hit_rate'] >= 0.90 and c['tokens_per_s_median'] >= a.threshold * a.a_std}
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps(res['verdict']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
