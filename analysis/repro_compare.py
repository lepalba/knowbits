"""
Reproducibility check of the release (owner 21.10): the train loss of a run cut by `train_p4 --stop_after` against the saved log.csv of the
original run, step by step. Criterion (owner): agreement within bf16 noise -- the relative divergence |L_new - L_ref| / L_ref <= 1e-3 at
step 300 and the trajectory does not diverge; operationalized (before the run, journal 21.10): <= the same tolerance at EVERY logged step
of the last third (200..300). The saved log is checked against its sha256 in manifests/run_logs.json when a key is given. Writes repro.json
into the new run directory and prints one line per run.

    python analysis/repro_compare.py $KNOWBITS_OUT_ROOT/out/p4_4c_A_512_repro run-logs/p4_4c_A_512/log.csv \
        --manifest manifests/run_logs.json --key p4_4c_A_512/log.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys


def losses(path):
    return {int(r['step']): float(r['loss']) for r in csv.DictReader(open(path)) if r.get('loss')}


def compare(new, ref, at=300, tol=1e-3, tail_from=200):
    common = sorted(set(new) & set(ref))
    rel = {s: abs(new[s] - ref[s]) / abs(ref[s]) for s in common}
    tail = [s for s in common if tail_from <= s <= at]
    return {'steps_compared': len(common), 'rel_at_0': rel.get(0), 'rel_at': rel.get(at), 'at': at, 'tol': tol,
            'max_rel_tail': max(rel[s] for s in tail) if tail else None, 'tail': [tail_from, at],
            'ok_at': rel.get(at) is not None and rel[at] <= tol, 'ok_tail': bool(tail) and max(rel[s] for s in tail) <= tol,
            'by_step': {str(s): {'new': new[s], 'ref': ref[s], 'rel': rel[s]} for s in common if s <= at}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('ref_log')
    ap.add_argument('--manifest', default=None)
    ap.add_argument('--key', default=None, help='the file in manifests/run_logs.json, e.g. p4_4c_A_512/log.csv')
    ap.add_argument('--at', type=int, default=300)
    ap.add_argument('--tol', type=float, default=1e-3)
    ap.add_argument('--tail-from', type=int, default=200)
    a = ap.parse_args(argv)
    if a.manifest and a.key:
        want = json.load(open(a.manifest))['files'][a.key]['sha256']
        got = hashlib.sha256(open(a.ref_log, 'rb').read()).hexdigest()
        assert got == want, f'{a.ref_log}: sha256 {got[:12]} is not the manifest\'s {want[:12]}'
    res = compare(losses(os.path.join(a.run, 'log.csv')), losses(a.ref_log), a.at, a.tol, a.tail_from)
    res['ok'] = res['ok_at'] and res['ok_tail']
    json.dump(res, open(os.path.join(a.run, 'repro.json'), 'w'), indent=1)
    print(f"{os.path.basename(a.run.rstrip('/'))}: rel at step {a.at} {res['rel_at']:.2e}, max rel over {a.tail_from}..{a.at} "
          f"{res['max_rel_tail']:.2e}, step 0 {res['rel_at_0']:.2e} -> {'OK' if res['ok'] else 'NOT OK'} (tol {a.tol:g})")
    return 0 if res['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
