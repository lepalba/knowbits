"""
The host update per step (owner 29.10, a record for §6.3 and the optimizer backlog; no new runs): per arm -- the rows a micro-batch reads
(log.csv `rows_per_micro`, the median over the steps from 100 on), the rows of a step with their repeats across the micro-batches
(that × accum; the unique rows of a step -- StepGrads.total -- are not logged, so this is an upper bound of them), the host 8-bit Adam of
a step (result.json `bus_timing.adam_ms`, the median over the steps from 100 on) and its cost per 1 000 of those rows (a lower bound of
the cost per 1 000 unique rows); the threads of the host update -- the bus's pool (memory_bus.Bus: 3 workers; the step's Adam is one
task in it) and torch's intra-op threads of the process (torch.get_num_threads() under the run's environment).

    python analysis/host_rows.py nocache=<run dir> cache=<run dir> M_std_cache=<run dir> --out results/cache_check/host_rows.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics as st
import sys


def arm(run):
    raw = open(f'{run}/log.csv', 'rb').read()
    rows = [r for r in csv.DictReader(open(f'{run}/log.csv')) if int(r['step']) >= 100]
    cfg = json.load(open(f'{run}/config.json'))
    bt = json.load(open(f'{run}/result.json'))['bus_timing']
    rpm = st.median(float(r['rows_per_micro']) for r in rows)
    per_step = rpm * cfg['accum']
    return {'rows_per_micro_median': rpm, 'accum': cfg['accum'], 'rows_per_step_with_repeats': per_step, 'adam_ms': bt['adam_ms'],
            'adam_ms_per_1000_rows': bt['adam_ms'] / (per_step / 1000), 'logged_steps': len(rows),
            'log_csv': {'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('arms', nargs='+', help='name=run_dir')
    ap.add_argument('--out', required=True)
    ap.add_argument('--threads', type=int, default=None, help='torch.get_num_threads() under the run environment (recorded)')
    a = ap.parse_args(argv)
    res = {'bus_pool_workers': 3, 'adam_tasks_per_step': 1, 'torch_intra_op_threads': a.threads,
           'note': 'rows of a step with repeats across micro-batches (unique rows per step not logged): an upper bound of the unique rows, '
                   'so the cost per 1 000 rows is a lower bound of the cost per 1 000 unique rows'}
    for x in a.arms:
        nm, run = x.split('=', 1)
        res[nm] = arm(run)
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
