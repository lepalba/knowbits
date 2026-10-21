"""
Phase 4a, the PHASE4 notes (not in this repository) section 1.4, checks before the runs (owner, the project log, 11.10): in a GPU window between the arms of step 6,
with the host CPU otherwise idle.

(a) identity: the memory behind the bus (mem_mode='bus': host store, side stream, background threads) and the same store on the
    card (mem_mode='cardstore': CardBus -- the same gathers and updates in the same order, synchronous) give the same loss at every
    step up to bf16: max_t |L_bus - L_card| / L_card <= 2^-8 (named before the test, the project log, 11.10). On the step-0 stand (bioS only,
    mix_0), shape 3⊗4 d = 384, 50 steps, row update exact (delay 0) and delayed by one step (delay 1). A failure is code 3.
(b) tokens/s of 3⊗4 d = 1856 on mix_4a without memory and with the memory behind the bus (delay 0 and 1), `--steps` steps each, the
    first two discarded; the owner's expectation: with memory >= 0.9 x without (record).
(c) bytes from the host per token (the bus counters).

    python bench/p4_bus.py --out $KNOWBITS_OUT_ROOT/p4_bus.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOL = 2.0 ** -8


def train(name, **kw):
    args = [f'--{k}={v}' for k, v in kw.items()] + [f'--out_dir=p4bench/{name}', '--eval_at_end=False', '--save_ckpt=False',
                                                     '--log_every=1']
    p = subprocess.run([sys.executable, os.path.join(ROOT, 'executables/python/train_p4.py')] + args, capture_output=True, text=True,
                       cwd=ROOT)
    if p.returncode != 0:
        print(p.stdout[-3000:], p.stderr[-3000:], flush=True)
        raise SystemExit(f'{name}: code {p.returncode}')
    out = os.path.join(os.environ.get('KNOWBITS_OUT_ROOT', '.'), 'p4bench', name)
    res = json.load(open(os.path.join(out, 'result.json')))
    import csv
    rows = list(csv.DictReader(open(os.path.join(out, 'log.csv'))))
    return res, rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--mix0', default='phase4/mix_0')
    ap.add_argument('--mix4a', default='phase4/mix_4a')
    ap.add_argument('--tokenizer', default='phase4/tokenizer_16k.json')
    ap.add_argument('--steps', type=int, default=12)
    ap.add_argument('--micro', type=int, default=16)
    ap.add_argument('--skip', default='', help='comma list: identity,timing')
    a = ap.parse_args(argv)
    res = {'tolerance_rel': TOL}
    skip = set(a.skip.split(',')) - {''}
    if 'identity' not in skip:
        small = dict(mix_dir=a.mix0, tokenizer=a.tokenizer, n_layer=3, loop_iters=4, n_embd=384, n_head=6, learning_rate=1.5e-3,
                     max_steps=50, micro_batch=16)
        res['identity'] = {}
        for delay in (0, 1):
            rb, _ = train(f'id_bus_d{delay}', mem_mode='bus', mem_row_delay=delay, **small)
            rc, _ = train(f'id_card_d{delay}', mem_mode='cardstore', mem_row_delay=delay, **small)
            lb, lc = np.array(rb['losses']), np.array(rc['losses'])
            rel = np.abs(lb - lc) / lc
            res['identity'][f'delay{delay}'] = {'max_rel': float(rel.max()), 'mean_rel': float(rel.mean()), 'steps': len(lb),
                                                'loss_first_last_bus': [float(lb[0]), float(lb[-1])],
                                                'loss_first_last_card': [float(lc[0]), float(lc[-1])], 'pass': bool(rel.max() <= TOL)}
            print(f"(а) задержка {delay}: max |ΔL|/L = {rel.max():.2e} (допуск {TOL:.2e}) — "
                  f"{'проходит' if rel.max() <= TOL else 'НЕ ПРОХОДИТ'}", flush=True)
    if 'timing' not in skip:
        big = dict(mix_dir=a.mix4a, tokenizer=a.tokenizer, n_layer=3, loop_iters=4, n_embd=1856, n_head=29, learning_rate=6e-4,
                   max_steps=a.steps, micro_batch=a.micro)
        res['timing'] = {}
        for name, kw in (('none', dict(mem_mode='none')), ('bus_d0', dict(mem_mode='bus', mem_row_delay=0)),
                         ('bus_d1', dict(mem_mode='bus', mem_row_delay=1))):
            r, rows = train(f'tm_{name}', **big, **kw)
            tps = [float(x['tokens_per_s']) for x in rows[2:]]
            cell = {'tokens_per_s_median': float(np.median(tps)), 'ms_per_step_median': float(np.median([float(x['ms_per_step'])
                                                                                                        for x in rows[2:]])),
                    'steps_timed': len(tps), 'rows_per_micro_mean': float(np.mean([float(x['rows_per_micro']) for x in rows]))}
            last = rows[-1]
            tokens = float(last['tokens'])
            cell['bytes_h2d_per_token'] = float(last['bytes_h2d']) / tokens
            cell['bytes_d2h_per_token'] = float(last['bytes_d2h']) / tokens
            res['timing'][name] = cell
            print(f"(б) {name}: {cell['tokens_per_s_median']:,.0f} ток/с, {cell['ms_per_step_median']:.0f} мс/шаг; с хоста "
                  f"{cell['bytes_h2d_per_token']:,.0f} Б/ток", flush=True)
        base = res['timing']['none']['tokens_per_s_median']
        for name in ('bus_d0', 'bus_d1'):
            res['timing'][name]['ratio_to_none'] = res['timing'][name]['tokens_per_s_median'] / base
    json.dump(res, open(a.out, 'w'), indent=1)
    bad = any(not v['pass'] for v in res.get('identity', {}).values())
    return 3 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
