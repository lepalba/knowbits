"""
Pre-check of arm D (the PHASE35 notes (not in this repository) section 2.2 with the owner's amendments of 06.10, the project log, 06.10 11:06): can a
query trained ONLY by a contrastive loss, detached from the LM, give a hard top-4 address over 2^17 frozen random keys
that is the same across forms (biography <-> question) and different across people?

    h   -- output of the last block at the end of pass 1 of an A checkpoint (R3′ at N* = 80K), at read points
    q   = normalize(W_q · RMSNorm(h)),  W_q 222 -> 64, init N(0, 0.02)
    L_inv -- symmetric InfoNCE, τ = 0.1: positives -- read points of two random attributes (may coincide) in two
             biographies of the same person with different plans; negatives -- the other people of the batch
    keys -- 131 072 random unit vectors (seed 0), frozen; the address is the top-4 by cosine

Training people: 20 000 of the stand, disjoint from the evaluation pool. Evaluation: the pool of section 3.1 (2000
bio-only people, seed 7), primary attributes birth_city, work_city: Jaccard top-4 of the same person biography <->
question (the condition, >= 0.75), of different people (2000 random pairs, biography-biography and question-biography,
the max of the two; the condition, <= 0.05); for the record: biography <-> biography of the same person (a second plan)
and two different attributes of the same person in one biography. The same metrics with a random W_q (seed 0) next to it.

    python eval/precheck_d.py out/p35_A_N80k_s2 --data $KNOWBITS_DATA_ROOT/bios/N80000_s1

Written atomically to precheck_d.json in the run directory. Evaluation only; the model is frozen.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.bios.generate import ATTRS                     # noqa: E402
from data.bios.loader import BiosData                    # noqa: E402
from eval import latent_probe as lp                      # noqa: E402
from eval.by_passes import write_atomic                  # noqa: E402
from eval.invariance import load                         # noqa: E402
from eval.knowbits import BitsEvaluator                  # noqa: E402
from memory import rms_norm                              # noqa: E402

DK, SLOTS, TOPK, TAU = 64, 1 << 17, 4, 0.1


@torch.no_grad()
def end_of_pass1(model, seqs, batch_size=256):
    """ seqs: [(ids, [positions])] -> list of (len(positions), d) tensors: the last block's output on pass 1. """
    out = [None] * len(seqs)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]))
    got = {}
    hook = model.transformer.h[-1].register_forward_hook(lambda m, i, o: got.__setitem__('h', o))
    try:
        for s in range(0, len(order), batch_size):
            chunk = order[s:s + batch_size]
            width = max(len(seqs[i][0]) for i in chunk)
            x = torch.full((len(chunk), width), seqs[chunk[0]][0][0], dtype=torch.long)
            for r, i in enumerate(chunk):
                x[r, :len(seqs[i][0])] = torch.tensor(seqs[i][0], dtype=torch.long)
            model(x, loop_iters=1)               # causal: right padding does not touch earlier positions
            for r, i in enumerate(chunk):
                out[i] = got['h'][r, seqs[i][1]].float().clone()
    finally:
        hook.remove()
    return out


def address(wq, h, keys):
    q = F.normalize(rms_norm(h) @ wq, dim=-1)
    return (q @ keys.t()).topk(TOPK, dim=-1).indices


def jaccard(a, b):
    a, b = a.tolist(), b.tolist()
    return float(np.mean([len(set(x) & set(y)) / len(set(x) | set(y)) for x, y in zip(a, b)]))


def train_wq(h1, h2, steps, seed, log_every=500, same_attr=False):
    """ h1, h2: (P, 6, d) states at the six read points of two biographies per person. `same_attr` (variant 2,
    owner 06.10): one attribute per step for the whole batch -- positives are that attribute in the two
    biographies, negatives the same attribute of the other people of the batch. """
    g = torch.Generator().manual_seed(seed)
    wq = (0.02 * torch.randn(h1.shape[-1], DK, generator=g)).requires_grad_()
    opt = torch.optim.Adam([wq], lr=1e-3)
    P = h1.shape[0]
    hist = []
    for step in range(steps):
        idx = torch.randperm(P, generator=g)[:512]
        if same_attr:
            a = torch.full((len(idx),), int(torch.randint(6, (1,), generator=g)))
            b = a
        else:
            a = torch.randint(6, (len(idx),), generator=g)
            b = torch.randint(6, (len(idx),), generator=g)
        q1 = F.normalize(rms_norm(h1[idx, a]) @ wq, dim=-1)
        q2 = F.normalize(rms_norm(h2[idx, b]) @ wq, dim=-1)
        logits = q1 @ q2.t() / TAU
        tgt = torch.arange(len(idx))
        loss = (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.t(), tgt)) / 2
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % log_every == 0 or step == steps - 1:
            hist.append((step, round(loss.item(), 4)))
    return wq.detach(), hist


def metrics(wq, keys, ev_states, pairs):
    bio, bio2, q, cross = ev_states
    out = {}
    qn = lambda h: F.normalize(rms_norm(h) @ wq, dim=-1)
    for a in lp.PRIMARY:
        s_bio, s_q, s_bio2 = address(wq, bio[a], keys), address(wq, q[a], keys), address(wq, bio2[a], keys)
        xs, ys = pairs[:, 0], pairs[:, 1]
        qb, qq = qn(bio[a]), qn(q[a])
        same = [set(x) == set(y) for x, y in zip(s_bio.tolist(), s_q.tolist())]
        out[a] = {'own_bio_q': jaccard(s_bio, s_q), 'own_bio_bio': jaccard(s_bio, s_bio2),
                  'other_bio_bio': jaccard(s_bio[xs], s_bio[ys]),
                  'other_q_bio': jaccard(s_q[xs], s_bio[ys]),
                  'cos_own': (qb * qq).sum(-1).mean().item(),
                  'cos_other': max((qb[xs] * qb[ys]).sum(-1).mean().item(),
                                   (qq[xs] * qb[ys]).sum(-1).mean().item()),
                  'top4_identical': float(np.mean(same))}
    s1, s2 = address(wq, cross[0], keys), address(wq, cross[1], keys)
    prim = {k: float(np.mean([out[a][k] for a in lp.PRIMARY])) for k in out[lp.PRIMARY[0]]}
    prim['other'] = max(prim['other_bio_bio'], prim['other_q_bio'])
    prim['own_cross_attr'] = jaccard(s1, s2)
    return {'by_attr': out, 'primary': prim}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--data', required=True)
    ap.add_argument('--ckpt', default='ckpt.pt')
    ap.add_argument('--train-people', type=int, default=20000)
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--variant', type=int, default=1, choices=(1, 2),
                    help='1: positives -- two random attributes; 2: the same attribute, negatives too (06.10)')
    a = ap.parse_args(argv)
    t0 = time.time()
    torch.manual_seed(a.seed)

    model, at = load(os.path.join(a.run_dir, a.ckpt), 'cpu')
    data = BiosData(a.data, block_size=model.config.block_size)
    bio_only = np.load(os.path.join(a.data, 'bio_only.npy')).tolist()
    ev = BitsEvaluator(data, population=bio_only, subsample=2000)
    pool = list(ev.subsample)
    probe = lp.build(data, pool)

    # training people: disjoint from the pool, two biographies each with different plans
    rng = np.random.default_rng(a.seed)
    rest = np.setdiff1d(np.arange(len(data.people)), np.array(pool))
    train = rng.choice(rest, size=min(a.train_people, len(rest)), replace=False).tolist()
    seqs = []
    for i in train:
        p0 = lp.plan_of(i, 11, 0)
        r = 1
        while lp.plan_of(i, 11, r) == p0:
            r += 1
        for plan in (p0, lp.plan_of(i, 11, r)):
            ids, read, _ = lp.bio(data, i, plan)
            seqs.append((ids, [read[k] for k in ATTRS]))
    hs = end_of_pass1(model, seqs)
    h1 = torch.stack(hs[0::2])
    h2 = torch.stack(hs[1::2])

    # evaluation states: pool biographies (6 read points), a second plan per person for the primary attributes,
    # the questions of the primary attributes
    pb = [(ids, [read[k] for k in ATTRS]) for ids, read, _ in probe['bio']]
    hb = torch.stack(end_of_pass1(model, pb))                                   # (P, 6, d)
    col = {k: j for j, k in enumerate(ATTRS)}
    bio = {k: hb[:, col[k]] for k in lp.PRIMARY}
    bio2, q = {}, {}
    for k in lp.PRIMARY:
        seq2 = []
        for i, (ids, read, _) in zip(pool, probe['bio']):
            base = lp.plan_of(i, 1)
            ids2, read2, _ = lp.bio(data, i, lp.other_plan(i, 1, k, base))
            seq2.append((ids2, [read2[k]]))
        bio2[k] = torch.cat(end_of_pass1(model, seq2))
        q[k] = torch.cat(end_of_pass1(model, [(ids, [p]) for ids, p in probe['q'][k]]))
    cross = (hb[:, col['birth_city']], hb[:, col['work_city']])
    pg = np.random.default_rng([a.seed, 3])
    xs = pg.integers(len(pool), size=2000)
    ys = (xs + 1 + pg.integers(len(pool) - 1, size=2000)) % len(pool)
    pairs = np.stack([xs, ys], 1)

    kg = torch.Generator().manual_seed(0)
    w_rand = torch.randn(hb.shape[-1], DK, generator=kg)
    keys = F.normalize(torch.randn(SLOTS, DK, generator=kg), dim=-1)
    wq, hist = train_wq(h1, h2, a.steps, a.seed, same_attr=a.variant == 2)
    w0 = (0.02 * torch.randn(hb.shape[-1], DK, generator=torch.Generator().manual_seed(a.seed)))
    states = (bio, bio2, q, cross)
    res = {'run': os.path.basename(os.path.normpath(a.run_dir)), 'ckpt': a.ckpt, 'at_iter': at,
           'train_people': len(train), 'steps': a.steps, 'loss': hist,
           'trained': metrics(wq, keys, states, pairs),
           'random_wq': metrics(w_rand, keys, states, pairs),
           'init_wq': metrics(w0, keys, states, pairs), 'variant': a.variant,
           'seconds': round(time.time() - t0, 1)}
    p = res['trained']['primary']
    res['passes'] = bool(p['own_bio_q'] >= 0.75 and p['other'] <= 0.05)
    write_atomic(os.path.join(a.run_dir, 'precheck_d.json' if a.variant == 1 else 'precheck_d_v2.json'), res)
    for tag in ('random_wq', 'init_wq', 'trained'):
        m = res[tag]['primary']
        print(f"{res['run']} {tag:9s}: свой био↔вопрос {m['own_bio_q']:.3f}, био↔био {m['own_bio_bio']:.3f}, "
              f"разные атрибуты {m['own_cross_attr']:.3f}; чужой {m['other']:.4f} "
              f"(био–био {m['other_bio_bio']:.4f}, вопрос–био {m['other_q_bio']:.4f}); cos(q) {m['cos_own']:.3f} / "
              f"{m['cos_other']:.3f}; top-4 целиком {m['top4_identical']:.3f}")
    print(f"{res['run']}: InfoNCE {hist[0][1]} -> {hist[-1][1]}; условие (свой >= 0.75, чужой <= 0.05): "
          f"{'проходит' if res['passes'] else 'НЕ проходит'} [{res['seconds']} с]")
    return 0


if __name__ == '__main__':
    sys.exit(main())
