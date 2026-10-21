"""
Phase 4a, the PHASE4 notes (not in this repository) section 1.3 / 6.2: candidates per position BY SOURCE (text / bioS) -- the causal set of the I-sum read at
every position of a sample of training rows (the loader's events, data/phase4/loader.py), split by the source of the position's
document: mean over all positions, mean over the positions that read (>= 1 candidate), p90, maximum, share of reading positions;
and the activations by key class (names bioS / values bioS / other bioS / entity text / lower text) -- the composition of the keys.

    python data/phase4/cand_stats.py $D/phase4/mix_4a --rows 512
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from data.phase4.index import CLASS_NAMES                               # noqa: E402
from data.phase4.loader import Keys, Stream                             # noqa: E402
from data.phase4.mix import TEXT                                        # noqa: E402


def cand_sets(x, ev_row, ev_pos, ev_end):
    """ the set of candidate rows of every position of a (1, T) row (the memory's mask) """
    T = x.shape[1]
    doc = (x == 0).long().cumsum(1)
    t = torch.arange(T)
    ev_doc = doc.gather(1, ev_pos.clamp_min(0))
    mask = (ev_row >= 0)[:, None, :] & (ev_pos[:, None, :] <= t[None, :, None]) & (ev_doc[:, None, :] == doc[:, :, None])
    if ev_end is not None:
        mask = mask & (t[None, :, None] < ev_end[:, None, :])
    rows = ev_row[0]
    return [frozenset(rows[mask[0, i]].tolist()) for i in range(T)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('mix')
    ap.add_argument('--rows', type=int, default=512)
    ap.add_argument('--block', type=int, default=1024)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--window', type=int, default=0)
    ap.add_argument('--out-name', default='index_r1_cand.json')
    a = ap.parse_args(argv)
    keys = Keys(a.mix, window=a.window)
    nowin = Keys(a.mix, window=0) if a.window else None
    mism, compared = 0, 0
    kcls = np.load(os.path.join(a.mix, 'index_r1.npz'))['key_class']
    d = np.load(os.path.join(a.mix, 'docs.npz'))
    st = Stream(a.mix, a.block, 1)
    pick = np.sort(np.random.default_rng([a.seed, 71]).choice(st.n_rows, size=min(a.rows, st.n_rows), replace=False))
    per = {'text': [], 'bioS': []}
    act = np.zeros(len(CLASS_NAMES) + 1, dtype=np.int64)
    for r in pick:
        x, _ = st.micro(int(r))
        ev_row, ev_pos, ev_end = keys.events(x)
        T = x.shape[1]
        sets = cand_sets(x, ev_row, ev_pos, ev_end)
        n = np.array([len(c) for c in sets])
        gpos = int(r) * a.block + np.arange(T)
        di = np.searchsorted(d['offset'], gpos, side='right') - 1
        src = d['source'][di]
        if nowin is not None:                    # the test of the owner: on bioS positions the sets with and without the window agree
            s0 = cand_sets(x, *nowin.events(x))
            for t in np.flatnonzero(src != TEXT):
                compared += 1
                mism += sets[t] != s0[t]
        per['text'].append(n[src == TEXT])
        per['bioS'].append(n[src != TEXT])
        rows = ev_row[ev_row >= 0].numpy()
        c = kcls[rows]
        act += np.bincount(np.where(c >= 0, c, len(CLASS_NAMES)), minlength=len(CLASS_NAMES) + 1)
    out = {'rows': int(len(pick)), 'block': a.block, 'window': a.window}
    if nowin is not None:
        out['bios_positions_compared'] = compared
        out['bios_positions_mismatched'] = mism
    for s, v in per.items():
        v = np.concatenate(v) if v else np.zeros(0)
        rd = v[v > 0]
        out[s] = {'positions': int(len(v)), 'mean_all': float(v.mean()) if len(v) else None,
                  'mean_read': float(rd.mean()) if len(rd) else None, 'p90_all': float(np.quantile(v, 0.9)) if len(v) else None,
                  'max': int(v.max()) if len(v) else None, 'share_read': float((v > 0).mean()) if len(v) else None}
    tot = act.sum()
    out['activations_by_class'] = {nm: float(act[i] / max(1, tot)) for i, nm in enumerate(CLASS_NAMES)}
    json.dump(out, open(os.path.join(a.mix, a.out_name), 'w'), indent=1)
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
