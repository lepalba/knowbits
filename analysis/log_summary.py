"""
The tokens-per-second figure of the paper tables without the log itself (release, owner 21.10: log.csv lives in a release archive, the
repository keeps results/*.json only). For a run's log.csv: its size, sha256 and number of rows, and the median of the throughput column
(train_p4: `tokens_per_s`, train.py: `tokens_per_sec`) -- the number the tables print. Written next to the log as log_summary.json.
Likewise latent.csv of a memory arm (the gate and the read mass by row class at every eval, train.py): its sha256 and the last eval by pass
(Tab. R2: the mass on the full-name rows) -> latent_summary.json.

    python analysis/log_summary.py $KNOWBITS_OUT_ROOT/out/p4_A_std [more run dirs]
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import statistics as st
import sys

COLUMNS = ('tokens_per_s', 'tokens_per_sec')


def summary(run_dir):
    p = os.path.join(run_dir, 'log.csv')
    raw = open(p, 'rb').read()
    rows = list(csv.DictReader(open(p)))
    col = next(c for c in COLUMNS if rows and c in rows[0])
    v = [float(r[col]) for r in rows if r.get(col)]
    return {'log_csv': {'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest(), 'rows': len(rows)},
            'column': col, 'tokens_per_s_median': st.median(v) if v else None}


def latent_summary(run_dir):
    p = os.path.join(run_dir, 'latent.csv')
    raw = open(p, 'rb').read()
    rows = list(csv.DictReader(open(p)))
    last = rows[-1]['iter']
    by = {r['pass']: {k: float(v) for k, v in r.items() if k not in ('iter', 'pass', 'timestamp') and v not in ('', None)}
          for r in rows if r['iter'] == last}
    return {'latent_csv': {'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest(), 'rows': len(rows)}, 'last_iter': int(last), 'by_pass': by}


def main(argv=None):
    for d in (argv if argv is not None else sys.argv[1:]):
        if os.path.exists(os.path.join(d, 'log.csv')):
            s = summary(d)
            json.dump(s, open(os.path.join(d, 'log_summary.json'), 'w'), indent=1)
            print(f"{d}: {s['log_csv']['rows']} rows, median {s['column']} {s['tokens_per_s_median']:.0f}")
        if os.path.exists(os.path.join(d, 'latent.csv')):
            json.dump(latent_summary(d), open(os.path.join(d, 'latent_summary.json'), 'w'), indent=1)
    return 0


if __name__ == '__main__':
    sys.exit(main())
