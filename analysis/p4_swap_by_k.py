"""
Phase 4a, diagnostic (к) of 15.10 (owner): the full row swap (code 4a, swap_rows, all 6 name rows -> Y's) by k -- the number of X's facts
preceding the probed value in the probe biography (the position of the attribute in the probe's plan: seed (1, 2027, X, 0); 0 -- the
opening sentence). No new probes: the answers of one swap run are grouped by k. 500 bio-only X per class, seed 7 (as (г)-(и)).

    python analysis/p4_swap_by_k.py out/p4_step0b_M0 --device cpu
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.bios.generate import ATTRS, sample_plan                               # noqa: E402

KINDS = ('row', 'text', 'other', 'invalid')


def position(i, attr, seed=1):
    """ k: the position of `attr` in X's probe plan (evaluate.probe_bio) """
    plan = sample_plan(np.random.default_rng([seed, 2027, int(i), 0]))
    return [a for a, _ in plan].index(attr)


def by_k(records):
    out = {}
    for k in range(len(ATTRS)):
        r = [x for x in records if position(x[1], x[0]) == k]
        n = len(r)
        out[str(k)] = {c: sum(x[4] == c for x in r) / max(1, n) for c in KINDS} | {'n': n}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--people', type=int, default=500)
    ap.add_argument('--classes', default='10,300')
    a = ap.parse_args(argv)
    from data.phase4.evaluate import stand_of, swap_rows
    from data.phase4.loader import Keys
    from data.phase4.tokenizer import P4Tokenizer
    from model import GPT, GPTConfig
    root = os.environ.get('KNOWBITS_DATA_ROOT', 'data')
    cfg = json.load(open(os.path.join(a.run, 'config.json')))
    mix = os.path.join(root, cfg['mix_dir'])
    tok = P4Tokenizer(os.path.join(root, cfg['tokenizer']))
    ck = torch.load(os.path.join(a.run, 'ckpt.pt'), map_location='cpu')
    model = GPT(GPTConfig(**ck['model_args']))
    model.load_state_dict({k.replace('_orig_mod.', ''): v for k, v in ck['model'].items()})
    model.to(a.device).eval()
    dev = a.device
    if cfg.get('mem_mode') in ('bus', 'cardstore'):                              # the rows behind the bus (or on the card in tests): rows.pt
        from memory_bus import load_rows                         # phase 5a-0: bf16 or int8 rows.pt
        rows = load_rows(os.path.join(a.run, 'rows.pt'))
        rows_fn = lambda u: rows[u.cpu()].to(dev)                                # noqa: E731
    else:
        rows_fn = lambda u: model.memory.table[u.to(dev)]                        # noqa: E731
    keys = Keys(mix, index=cfg.get('mem_index', 'index_r1.npz'), window=cfg.get('mem_window', 0))
    s = stand_of(mix)
    ac = 'cuda' if dev.startswith('cuda') else 'cpu'
    out = {'run': a.run, 'people': a.people, 'by_class': {}}
    for e in (int(c) for c in a.classes.split(',')):
        bio = s.members(e, 'bio')
        pick = np.random.default_rng(7).permutation(len(bio))[:a.people]
        people = [int(bio[i]) for i in sorted(pick)]
        rec = []
        with torch.no_grad(), torch.autocast(ac, dtype=torch.bfloat16):
            sw = swap_rows(model, keys, rows_fn, tok, s, people, dev, records=rec)
        cell = {'swap': sw['all'], 'by_k': by_k(rec)}
        out['by_class'][str(e)] = cell
        for k, m in cell['by_k'].items():
            print(f"E = {e}, k = {k}: по строке Y {100 * m['row']:.1f} по тексту X {100 * m['text']:.1f} третий {100 * m['other']:.1f} "
                  f"невалидно {100 * m['invalid']:.1f} (n {m['n']})", flush=True)
    json.dump(out, open(os.path.join(a.run, 'swap_by_k.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
