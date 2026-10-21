"""
Pre-check of arm D′ (owner's decision of 06.10, the project log, 06.10 11:17): a frozen random query over frozen random keys,
read by a softmax over the top-32 -- the address of M5 made sparse.

    h  -- output of the last block at the end of pass 1 of an A checkpoint, at the read points (positions after the name)
    q  = normalize(RMSNorm(h) · W_q),  W_q 222 -> 64 random, frozen (seed 0, the matrix of the pre-check of 03.10)
    K  -- 131 072 × 64 random unit keys, frozen (seed 0)
    w  = softmax over the top-32 of q·Kᵀ / τ,  τ ∈ {0.02, 0.05}

Metrics on the pool of section 3.1 (2000 bio-only people, primary attributes birth_city, work_city): cos(w) of the same
person biography <-> question (same attribute) and of different people (2000 pairs, the max of biography-biography and
question-biography), the effective number of slots exp(H(w)), Jaccard of the top-32. Condition to run D′: cos(w) own
>= 0.85 and other <= 0.05 at some τ (the same τ on every A checkpoint).

    python eval/precheck_dprime.py out/p35_A_N80k_s2 --data $KNOWBITS_DATA_ROOT/bios/N80000_s1

Written atomically to precheck_dprime.json in the run directory. Evaluation only.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.bios.loader import BiosData                    # noqa: E402
from eval import latent_probe as lp                      # noqa: E402
from eval.by_passes import write_atomic                  # noqa: E402
from eval.invariance import load                         # noqa: E402
from eval.knowbits import BitsEvaluator                  # noqa: E402
from eval.precheck_d import end_of_pass1, jaccard        # noqa: E402
from memory import rms_norm                              # noqa: E402

DK, SLOTS, TOPK = 64, 1 << 17, 32


def read(h, wq, keys, tau):
    """ -> (top-32 slot indices (P, 32), their weights (P, 32)) """
    q = F.normalize(rms_norm(h) @ wq, dim=-1)
    top = (q @ keys.t()).topk(TOPK, dim=-1)
    return top.indices, torch.softmax(top.values / tau, dim=-1)


def cos_w(i1, w1, i2, w2):
    """ cosine of two sparse weight vectors given as (indices, weights), row by row """
    out = []
    for a, x, b, y in zip(i1.tolist(), w1.tolist(), i2.tolist(), w2.tolist()):
        da = dict(zip(a, x))
        dot = sum(v * da.get(k, 0.0) for k, v in zip(b, y))
        out.append(dot / (np.linalg.norm(x) * np.linalg.norm(y)))
    return float(np.mean(out))


def eff_slots(w):
    return float(torch.exp(-(w * w.clamp_min(1e-30).log()).sum(-1)).mean())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--data', required=True)
    ap.add_argument('--ckpt', default='ckpt.pt')
    ap.add_argument('--taus', type=float, nargs='+', default=[0.02, 0.05])
    a = ap.parse_args(argv)

    model, at = load(os.path.join(a.run_dir, a.ckpt), 'cpu')
    data = BiosData(a.data, block_size=model.config.block_size)
    bio_only = np.load(os.path.join(a.data, 'bio_only.npy')).tolist()
    ev = BitsEvaluator(data, population=bio_only, subsample=2000)
    pool = list(ev.subsample)
    probe = lp.build(data, pool)
    g = torch.Generator().manual_seed(0)
    wq = torch.randn(model.config.n_embd, DK, generator=g)
    keys = F.normalize(torch.randn(SLOTS, DK, generator=g), dim=-1)
    pg = np.random.default_rng([0, 3])
    xs = pg.integers(len(pool), size=2000)
    ys = (xs + 1 + pg.integers(len(pool) - 1, size=2000)) % len(pool)

    states = {}
    for k in lp.PRIMARY:
        states[k] = (torch.cat(end_of_pass1(model, [(ids, [read_[k]]) for ids, read_, _ in probe['bio']])),
                     torch.cat(end_of_pass1(model, [(ids, [p]) for ids, p in probe['q'][k]])))
    res = {'run': os.path.basename(os.path.normpath(a.run_dir)), 'ckpt': a.ckpt, 'at_iter': at, 'by_tau': {}}
    for tau in a.taus:
        per = {}
        for k, (hb, hq) in states.items():
            ib, wb = read(hb, wq, keys, tau)
            iq, wq_ = read(hq, wq, keys, tau)
            per[k] = {'cos_w_own': cos_w(ib, wb, iq, wq_),
                      'cos_w_other': max(cos_w(ib[xs], wb[xs], ib[ys], wb[ys]),
                                         cos_w(iq[xs], wq_[xs], ib[ys], wb[ys])),
                      'eff_slots': (eff_slots(wb) + eff_slots(wq_)) / 2,
                      'jaccard_own': jaccard(ib, iq),
                      'jaccard_other': max(jaccard(ib[xs], ib[ys]), jaccard(iq[xs], ib[ys]))}
        prim = {m: float(np.mean([per[k][m] for k in lp.PRIMARY])) for m in per[lp.PRIMARY[0]]}
        prim['passes'] = bool(prim['cos_w_own'] >= 0.85 and prim['cos_w_other'] <= 0.05)
        res['by_tau'][str(tau)] = {'by_attr': per, 'primary': prim}
        print(f"{res['run']} τ = {tau}: cos(w) свой {prim['cos_w_own']:.3f}, чужой {prim['cos_w_other']:.4f}; "
              f"эфф. слотов {prim['eff_slots']:.1f}; Jaccard top-32 свой {prim['jaccard_own']:.3f}, чужой "
              f"{prim['jaccard_other']:.4f} -> {'проходит' if prim['passes'] else 'НЕ проходит'}")
    write_atomic(os.path.join(a.run_dir, 'precheck_dprime.json'), res)
    return 0


if __name__ == '__main__':
    sys.exit(main())
