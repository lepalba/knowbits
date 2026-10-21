"""
Step-3 diagnostics on CPU (owner's decision of 03.10), on the read points of section 3.1 -- the
same pool of 2000 bio-only people, the same biographies and questions (eval/latent_probe.py):

  (a)/(b) acc@1 and cos same/diff of the HIDDEN STATE, RMSNorm(h) without any projection, at
          the output of block 1 on pass 1 and at the end of every pass (output of the last block,
          before a memory read placed there). Slot-Jaccard has no meaning for a hidden state and is
          not computed. For memory models the state right after each memory read is added.
  (c)     resolution of the lookup: mean slot-Jaccard between DIFFERENT people (2000 random pairs
          X != Y per attribute: biography of X vs biography of Y, and question of X vs biography of
          Y), next to the same-person Jaccard; and the number of live slots per pass (distinct
          slots chosen over all read points of the pool).
  (d)     ‖α·W_o m‖ / ‖h‖ at the read points, per memory read: is the memory's output negligible?

    python eval/diag_step3.py out/rv_R3p_s1_lr1.5e-3 --data $KNOWBITS_DATA_ROOT/bios/N20000_s1

Written atomically to diag_step3.json in the run directory. Evaluation only.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.bios.loader import BiosData                    # noqa: E402
from eval import latent_probe as lp                      # noqa: E402
from eval.by_passes import write_atomic                  # noqa: E402
from eval.invariance import load                         # noqa: E402
from eval.knowbits import ATTRS, BitsEvaluator           # noqa: E402
from memory import rms_norm                              # noqa: E402


@torch.no_grad()
def states(model, seqs_pos, device, batch_size=128):
    """ seqs_pos: [(ids, pos)] -> {point: (P, d)} hidden states at the read points, and, for a
    model with memory, per memory call {'it', 'idx' (P,k), 'ratio' (P,)}. Points: 'blk1_p1',
    'end_p<k>' and, with memory, 'mem_p<k>' (the state right after the k-th memory read). """
    blocks = model.transformer.h
    mem = getattr(model, 'memory', None)
    out, calls = {}, []
    for s in range(0, len(seqs_pos), batch_size):
        chunk = seqs_pos[s:s + batch_size]
        width = max(len(ids) for ids, _ in chunk)
        x = torch.full((len(chunk), width), chunk[0][0][0], dtype=torch.long)
        for r, (ids, _) in enumerate(chunk):
            x[r, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        rows = torch.arange(len(chunk))
        pos = torch.tensor([p for _, p in chunk])
        got, n_calls, mem_calls = {}, [0] * len(blocks), []

        def block_hook(i):
            def hook(_m, _inp, o):
                k = n_calls[i]
                n_calls[i] += 1
                if i == 0 and k == 0:
                    got['blk1_p1'] = o[rows, pos].float()
                if i == len(blocks) - 1:
                    got[f'end_p{k + 1}'] = o[rows, pos].float()
            return hook

        def mem_hook(_m, inp, o):
            h = inp[0][rows, pos].float()
            y = o[rows, pos].float()
            mem_calls.append({'ratio': ((y - h).norm(dim=-1) / h.norm(dim=-1))})
            got[f'mem_p{len(mem_calls)}'] = y

        hs = [b.register_forward_hook(block_hook(i)) for i, b in enumerate(blocks)]
        if mem is not None:
            hs.append(mem.register_forward_hook(mem_hook))
            mem.trace = []
        try:
            model(x.to(device))
            tr = mem.trace if mem is not None else []
        finally:
            for h in hs:
                h.remove()
            if mem is not None:
                mem.trace = None
        for t, c in zip(tr, mem_calls):
            c.update(it=t['it'], idx=t['idx'][rows, pos].cpu(), q=t['q'][rows, pos].float().cpu())
        for k, v in got.items():
            out.setdefault(k, []).append(v.cpu())
        for j, c in enumerate(mem_calls):
            if len(calls) <= j:
                calls.append({'it': c.get('it', j), 'idx': [], 'ratio': [], 'q': []})
            calls[j]['idx'].append(c['idx'])
            calls[j]['q'].append(c['q'])
            calls[j]['ratio'].append(c['ratio'].cpu())
    out = {k: torch.cat(v) for k, v in out.items()}
    for c in calls:
        c['q'] = torch.cat(c['q'])
        c['idx'] = torch.cat(c['idx'])
        c['ratio'] = torch.cat(c['ratio'])
    return out, calls


def vec_metrics(a, b):
    """ acc@1 (form-2 query of X -> nearest form-1 state in the pool is X's) and cos same/diff,
    on RMSNorm of the states. """
    a = torch.nn.functional.normalize(rms_norm(a), dim=-1)
    b = torch.nn.functional.normalize(rms_norm(b), dim=-1)
    cos = b @ a.t()
    P = cos.shape[0]
    return {'acc1': (cos.argmax(1) == torch.arange(P)).float().mean().item(),
            'cos_same': cos.diag().mean().item(),
            'cos_diff': ((cos.sum() - cos.diag().sum()) / (P * (P - 1))).item()}


def jaccard(s1, s2):
    return float(np.mean([len(set(x) & set(y)) / len(set(x) | set(y))
                          for x, y in zip(s1.tolist(), s2.tolist())]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--data', required=True)
    ap.add_argument('--ckpt', default='ckpt.pt')
    ap.add_argument('--persons', type=int, default=2000)
    ap.add_argument('--pairs', type=int, default=2000)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args(argv)

    model, at = load(os.path.join(a.run_dir, a.ckpt), a.device)
    data = BiosData(a.data)
    bio_path = os.path.join(a.data, 'bio_only.npy')
    people = np.load(bio_path).tolist() if os.path.exists(bio_path) else None
    ev = BitsEvaluator(data, population=people, subsample=a.persons)
    probe = lp.build(data, ev.subsample)
    P = len(ev.subsample)
    g = np.random.default_rng(3)
    xs = g.integers(P, size=a.pairs)
    ys = (xs + g.integers(1, P, size=a.pairs)) % P            # Y != X
    xs, ys = torch.from_numpy(xs), torch.from_numpy(ys)

    res = {'run': os.path.basename(os.path.normpath(a.run_dir)), 'ckpt': a.ckpt,
           'at_iter': at, 'n_persons': P, 'n_pairs': a.pairs, 'by_attr': {}}
    live = {}
    for attr in ATTRS:
        f1 = [(ids, read[attr]) for ids, read, _ in probe['bio']]
        f2 = probe['q'][attr] if attr in lp.QUESTION_TYPE else probe['bio2'][attr]
        s1, c1 = states(model, f1, a.device, a.batch_size)
        s2, c2 = states(model, f2, a.device, a.batch_size)
        r = {'form2': 'question' if attr in lp.QUESTION_TYPE else 'bio',
             'hidden': {p: vec_metrics(s1[p], s2[p]) for p in s1}}
        if c1:
            r['memory'] = {}
            for m1, m2 in zip(c1, c2):
                it = m1['it']
                r['memory'][f'p{it + 1}'] = {
                    'jaccard_same': jaccard(m1['idx'], m2['idx']),
                    'jaccard_diff_bio': jaccard(m1['idx'][xs], m1['idx'][ys]),
                    'jaccard_diff_form2': jaccard(m2['idx'][xs], m1['idx'][ys]),
                    'ratio_bio_mean': m1['ratio'].mean().item(),
                    'ratio_bio_median': m1['ratio'].median().item(),
                    'ratio_form2_mean': m2['ratio'].mean().item(),
                    'ratio_form2_median': m2['ratio'].median().item()}
                if hasattr(model.memory, 'weights'):         # M4: the real read weights w
                    with torch.no_grad():
                        w1 = model.memory.weights(m1['q'].to(a.device)).float().cpu()
                        w2 = model.memory.weights(m2['q'].to(a.device)).float().cpu()
                    cosw = lambda u, v: torch.nn.functional.cosine_similarity(u, v, dim=-1).mean().item()
                    eff = lambda w: torch.exp(-(w * torch.log(w.clamp_min(1e-30))).sum(-1)).mean().item()
                    r['memory'][f'p{it + 1}'].update(
                        cos_w_same=cosw(w1, w2), cos_w_diff_bio=cosw(w1[xs], w1[ys]),
                        cos_w_diff_form2=cosw(w2[xs], w1[ys]), eff_slots=(eff(w1) + eff(w2)) / 2,
                        tau=model.memory.log_tau.exp().item())
                live.setdefault(it, set()).update(m1['idx'].flatten().tolist())
                live[it].update(m2['idx'].flatten().tolist())
        res['by_attr'][attr] = r
    if live:
        res['live_slots'] = {f'p{it + 1}': len(v) for it, v in sorted(live.items())}
    prim = [res['by_attr'][x] for x in lp.PRIMARY]
    res['primary_hidden'] = {p: {k: float(np.mean([r['hidden'][p][k] for r in prim]))
                                 for k in ('acc1', 'cos_same', 'cos_diff')}
                             for p in prim[0]['hidden']}
    if live:
        res['primary_memory'] = {p: {k: float(np.mean([r['memory'][p][k] for r in prim]))
                                     for k in prim[0]['memory'][p]}
                                 for p in prim[0]['memory']}
    name = 'diag_step3.json' if a.ckpt == 'ckpt.pt' else f'diag_step3@{os.path.splitext(a.ckpt)[0]}.json'
    write_atomic(os.path.join(a.run_dir, name), res)
    print(f"{res['run']} (iter {at})")
    for p, m in res['primary_hidden'].items():
        print(f"   h {p:<8} acc@1 {m['acc1']:.3f}  cos {m['cos_same']:.3f} / {m['cos_diff']:.3f}")
    for p, m in res.get('primary_memory', {}).items():
        print(f"   память {p}: Jaccard свой {m['jaccard_same']:.3f}, чужой био {m['jaccard_diff_bio']:.3f}, "
              f"чужой вопрос–био {m['jaccard_diff_form2']:.3f}; ‖вклад‖/‖h‖ био {m['ratio_bio_mean']:.3f} "
              f"(мед. {m['ratio_bio_median']:.3f}), вопрос {m['ratio_form2_mean']:.3f}; "
              f"живых слотов {res['live_slots'][p]}"
              + (f"; cos(w) свой {m['cos_w_same']:.3f}, чужой {m['cos_w_diff_bio']:.3f} / "
                 f"{m['cos_w_diff_form2']:.3f}, эфф. слотов {m['eff_slots']:.1f}, τ {m['tau']:.4f}"
                 if 'cos_w_same' in m else ''))
    return 0


if __name__ == '__main__':
    sys.exit(main())
