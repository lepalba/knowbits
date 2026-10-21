"""
Phase 4b, the condition of M-std-al (owner 16.10): identity of the bus and the card with the 4b keys and the alias table, by the rule of
11.10 (2×). The full 4b table does not fit the card, so the test runs on the 4b stream with a SMALL index ("mix_0 of 4b"): every admitted
row of a name form of a stand entity (key class 0) plus random other admitted rows (seed 1) up to `--rows`; the alias table recomputed on
it (data/phase4b/index.alias_remap). The std backbone (12 layers, d = 960, 15 heads, lr 6e-4, micro-batch 8), 50 steps, delay 0 -- runs bus,
card, card again; pass if max_t |L_bus − L_card| / L_card <= 2 × max_t |L_card − L_card′| / L_card.
Owner 17.10 (the noise of the card fell to ~1e-5, the 2× rule compared two zeros): pass if the ratio holds OR max_t |L_bus − L_card| <= 1e-3 nats,
AND the bus–card difference does not grow with the steps faster than the card–card one (OLS slopes over the steps: b_bc − b_cc > 2·√(SE_bc² + SE_cc²)
with b_bc > 0 -- a stop: a defect of the alias wiring). The series per step go into the json.

    python bench/p4b_alias_gate.py --build $D/phase4b --out $KNOWBITS_OUT_ROOT/p4b_alias_gate.json
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def small_index(build, rows, seed=1):
    from data.phase4b import facts, index
    from wordkeys import Lexicon
    mix = os.path.join(build, 'mix')
    z = dict(np.load(os.path.join(mix, 'index_r1.npz')))
    n = len(z['codes'])
    names = np.flatnonzero(z['key_class'] == 0)
    others = np.setdiff1d(np.arange(n), names)
    k = max(0, rows - len(names))
    pick = np.sort(np.concatenate([names[:rows], np.random.default_rng(seed).choice(others, size=min(k, len(others)), replace=False)]))
    sub = {key: (v[pick] if getattr(v, 'shape', ()) and v.shape[:1] == (n,) else v) for key, v in z.items()}
    np.savez(os.path.join(mix, 'index_r1_small.npz'), **sub)
    fm = pickle.load(open(os.path.join(build, 'forms.pkl'), 'rb'))
    lex = Lexicon.load(os.path.join(mix, 'index_r1_lex.npz'))
    labels = {e: facts.norm_words(lab) for e, lab in fm['labels'].items()}
    remap, st = index.alias_remap(sub['codes'], lex, fm['stand'], fm['hubs'], labels)
    np.savez(os.path.join(mix, 'index_alias_small.npz'), remap=remap)
    return {'rows': int(len(pick)), 'name_rows': int(min(len(names), rows))} | st


def slope(y):
    """ OLS slope of y over the steps and its standard error """
    t = np.arange(len(y), dtype=np.float64)
    tc, yc = t - t.mean(), y - y.mean()
    b = float((tc * yc).sum() / (tc * tc).sum())
    resid = yc - b * tc
    se = float(np.sqrt((resid ** 2).sum() / max(1, len(y) - 2) / (tc * tc).sum()))
    return b, se


def verdict(lb, lc, lc2, abs_max=1e-3):
    """ the per-step series and the rule of 17.10 (ratio <= 2x OR absolute <= abs_max nats; and no faster growth than card–card) """
    r_bc, r_cc = np.abs(lb - lc) / lc, np.abs(lc2 - lc) / lc
    a_bc = np.abs(lb - lc)
    b_bc, se_bc = slope(r_bc)
    b_cc, se_cc = slope(r_cc)
    ratio_pass = bool(r_bc.max() <= 2 * r_cc.max())
    abs_pass = bool(a_bc.max() <= abs_max)
    grows = bool(b_bc > 0 and b_bc - b_cc > 2 * np.sqrt(se_bc ** 2 + se_cc ** 2))
    return {'steps': len(lb), 'bus_card_max_rel': float(r_bc.max()), 'card_card_max_rel': float(r_cc.max()), 'bus_card_max_abs': float(a_bc.max()),
            'ratio_pass': ratio_pass, 'abs_pass': abs_pass, 'slope_bc': b_bc, 'slope_bc_se': se_bc, 'slope_cc': b_cc, 'slope_cc_se': se_cc,
            'grows_faster': grows, 'pass': bool((ratio_pass or abs_pass) and not grows),
            'series': {'loss_bus': lb.tolist(), 'loss_card': lc.tolist(), 'loss_card2': lc2.tolist(), 'rel_bc': r_bc.tolist(), 'rel_cc': r_cc.tolist()}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--rows', type=int, default=327_561)
    ap.add_argument('--steps', type=int, default=50)
    a = ap.parse_args(argv)
    from bench.p4_bus import train
    info = small_index(a.build, a.rows)
    root = os.environ.get('KNOWBITS_DATA_ROOT', 'data')
    mix = os.path.relpath(os.path.join(a.build, 'mix'), root)
    tok = os.path.relpath(os.path.join(a.build, 'tokenizer_16k.json'), root)
    small = dict(mix_dir=mix, tokenizer=tok, n_layer=12, loop_iters=1, n_embd=960, n_head=15, learning_rate=6e-4, max_steps=a.steps,
                 micro_batch=8, mem_index='index_r1_small.npz', mem_alias='index_alias_small.npz', mem_row_delay=0, warmup_steps=5)
    rb, _ = train('al_id_bus', mem_mode='bus', **small)
    rc, _ = train('al_id_card', mem_mode='cardstore', **small)
    rc2, _ = train('al_id_card2', mem_mode='cardstore', **small)
    lb, lc, lc2 = (np.array(r['losses']) for r in (rb, rc, rc2))
    res = {'index': info} | verdict(lb, lc, lc2)
    print(f"тождество 4b с алиасами: шина–карта {res['bus_card_max_rel']:.2e} отн. ({res['bus_card_max_abs']:.2e} нат), карта–карта "
          f"{res['card_card_max_rel']:.2e}; 2× — {res['ratio_pass']}, абс. ≤ 1e-3 — {res['abs_pass']}; наклоны b_bc {res['slope_bc']:.2e} ± "
          f"{res['slope_bc_se']:.1e}, b_cc {res['slope_cc']:.2e} ± {res['slope_cc_se']:.1e}, растёт быстрее — {res['grows_faster']}; "
          f"{'ПРОХОДИТ' if res['pass'] else 'НЕ ПРОХОДИТ'}", flush=True)
    json.dump(res, open(a.out, 'w'), indent=1)
    return 0 if res['pass'] else 3


if __name__ == '__main__':
    sys.exit(main())
