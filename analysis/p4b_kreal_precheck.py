"""
Phase 4b, pre-check of κ-real (eval/kappa_real.py) on phase-4a checkpoints (owner 15.10; the spec's "κ-real reproduces κ" was withdrawn):
bioS people as entities, classes E as buckets. Per run and class E, bio-only and QA people separately: per attribute 5 000 pairs (X, Y) with
different values (sample_pairs, seed 1), the canonical prompt of X (template 0, up to the value), the value ' ' + v; κ-real of the class --
the mean over the 6 attributes (by the sum -- the verdict; per token -- a record; pairs whose verdicts differ). Recall (mean) -- from the
run's result.json.

    python analysis/p4b_kreal_precheck.py out/p4_A_std out/p4_M_std --device cuda

Owner 16.10 (the pairwise κ-real has a ceiling -- error of §3): the pre-check again with two measures on the same queries -- κ-real@64 (the
value of X against 63 distractors by frequency over the stand's values of the attribute, X's value excluded; chance 1/64) and the greedy
extraction (eval/greedy.py; a hit -- the value contained in the normalized answer); per (class, part, attribute) `--queries` people
(sample_queries, seed 1). The conditions for each measure as before (non-decreasing in E on both arms; M − A at E = 10 >= 20 pp; >= 0 at all
E); the main measure -- κ-real@64 if it passes, else the greedy one if it passes, else none (stop). `--pairs 0` -- no pairwise κ-real.
Writes <run_m>/kreal_precheck_k64.json.

    python analysis/p4b_kreal_precheck.py out/p4_A_std out/p4_M_std --device cuda --k 64 --queries 1000 --pairs 0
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

from analysis.p4_token_diff import load                                         # noqa: E402
from data.bios.generate import ATTRS                                             # noqa: E402
from eval.kappa_real import kappa_real, kappa_real_k, sample_pairs, sample_queries, value_pool   # noqa: E402
from eval import greedy                                                          # noqa: E402


def logits_fn_of(model, keys, rows_fn, device):
    from data.phase4.loader import localize
    ac = 'cuda' if str(device).startswith('cuda') else 'cpu'

    @torch.no_grad()
    def f(x):
        x = x.cpu()
        if rows_fn is not None:
            ev_row, ev_pos, ev_end = keys.events(x)
            u, loc = localize(ev_row)
            model.memory.ext = (loc.to(device), ev_pos.to(device), rows_fn(u), None if ev_end is None else ev_end.to(device))
        try:
            with torch.autocast(ac, dtype=torch.bfloat16):
                logits, _ = model(x.to(device), x.to(device))                    # with targets: logits at every position
        finally:
            if rows_fn is not None:
                model.memory.ext = None
        return logits
    return f


def run_one(run, device, n_pairs, batch_size, k=0, n_queries=0):
    from data.phase4.evaluate import canonical_prompt, stand_of
    from data.phase4.loader import Keys
    from data.phase4.tokenizer import P4Tokenizer
    root = os.environ.get('KNOWBITS_DATA_ROOT', 'data')
    model, cfg, rows_fn = load(run, device)
    mix = os.path.join(root, cfg['mix_dir'])
    tok = P4Tokenizer(os.path.join(root, cfg['tokenizer']))
    keys = Keys(mix, index=cfg.get('mem_index', 'index_r1.npz'), window=cfg.get('mem_window', 0)) if rows_fn is not None else None
    s = stand_of(mix)
    f = logits_fn_of(model, keys, rows_fn, device)
    res = json.load(open(os.path.join(run, 'result.json')))
    pools = {a: value_pool({i: p.values[a] for i, p in enumerate(s.people)}) for a in ATTRS} if k else {}
    out = {'run': run, 'by_class': {}}
    for e in s.classes():
        cell = {'recall_mean': res['by_class'][str(e)]['recall']['mean']}
        for part in ('bio', 'qa'):
            people = [int(x) for x in s.members(e, part)]
            by_attr, by_k, by_g = {}, {}, {}
            for a in ATTRS:
                vals = {x: [s.people[x].values[a]] for x in people}
                prompt = lambda x: canonical_prompt(tok, s.people[x], a)            # noqa: E731
                if n_pairs:
                    by_attr[a] = kappa_real(f, sample_pairs(people, vals, n_pairs, seed=1), prompt,
                                            lambda y: tok.encode(' ' + s.people[y].values[a]), device, batch_size)
                if k:
                    qs = sample_queries(people, vals, n_queries, seed=1)
                    pool, freq = pools[a]
                    by_k[a] = kappa_real_k(f, qs, prompt, lambda v: tok.encode(' ' + v), lambda x: s.people[x].values[a],
                                           lambda x: [s.people[x].values[a]], pool, freq, k=k, seed=1, device=device,
                                           batch_size=batch_size)
                    by_g[a] = greedy.extract(f, tok, qs, prompt, lambda x: [s.people[x].values[a]], batch_size=batch_size)
            c = {}
            if n_pairs:
                c |= {'kappa': float(np.mean([r['kappa'] for r in by_attr.values()])),
                      'kappa_mean': float(np.mean([r['kappa_mean'] for r in by_attr.values()])),
                      'disagree': int(sum(r['disagree'] for r in by_attr.values())), 'n': int(sum(r['n'] for r in by_attr.values())),
                      'by_attr': by_attr}
            if k:
                c |= {'k64': float(np.mean([r['kappa'] for r in by_k.values()])),
                      'k64_mean': float(np.mean([r['kappa_mean'] for r in by_k.values()])),
                      'greedy': float(np.mean([r['acc'] for r in by_g.values()])),
                      'greedy_empty': float(np.mean([r['empty'] for r in by_g.values()])),
                      'n_queries': int(sum(r['n'] for r in by_k.values())), 'by_attr_k64': by_k, 'by_attr_greedy': by_g}
            cell[part] = c
        out['by_class'][str(e)] = cell
        b = cell['bio']
        msg = [f"{os.path.basename(run)} E = {e}:"]
        if n_pairs:
            msg.append(f"κ-real bio {100 * b['kappa']:.2f} (на токен {100 * b['kappa_mean']:.2f}, расхождений {b['disagree']} из {b['n']}); "
                       f"QA {100 * cell['qa']['kappa']:.2f};")
        if k:
            msg.append(f"κ-real@{k} bio {100 * b['k64']:.2f} (на токен {100 * b['k64_mean']:.2f}), QA {100 * cell['qa']['k64']:.2f}; "
                       f"жадная bio {100 * b['greedy']:.2f} (пустых {100 * b['greedy_empty']:.1f} %), QA {100 * cell['qa']['greedy']:.2f};")
        msg.append(f"recall средний {100 * cell['recall_mean']:.2f}")
        print(' '.join(msg), flush=True)
    return out


def verdict(out, key):
    """ the pre-check conditions on measure `key` (bio): non-decreasing in E on both arms; M − A at the smallest E >= 0.20; >= 0 at all E """
    A, M = out['A']['by_class'], out['M']['by_class']
    Es = sorted(A, key=int)
    mono = {r: all(out[r]['by_class'][x]['bio'][key] <= out[r]['by_class'][y]['bio'][key] for x, y in zip(Es, Es[1:])) for r in 'AM'}
    gap = {e: M[e]['bio'][key] - A[e]['bio'][key] for e in Es}
    v = {'monotone_A': mono['A'], 'monotone_M': mono['M'], 'gap_M_minus_A': gap, 'gap10_ge_20': gap[Es[0]] >= 0.20,
         'gap_all_ge_0': all(g >= 0 for g in gap.values())}
    return v | {'pass': bool(v['monotone_A'] and v['monotone_M'] and v['gap10_ge_20'] and v['gap_all_ge_0'])}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_a')
    ap.add_argument('run_m')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--pairs', type=int, default=5000)
    ap.add_argument('--k', type=int, default=0, help='κ-real@k and the greedy extraction (owner 16.10: 64); 0 -- the pairwise pre-check only')
    ap.add_argument('--queries', type=int, default=1000)
    ap.add_argument('--batch-size', type=int, default=256)
    a = ap.parse_args(argv)
    out = {r: run_one(p, a.device, a.pairs, a.batch_size, a.k, a.queries) for r, p in (('A', a.run_a), ('M', a.run_m))}
    if not a.k:
        v = verdict(out, 'kappa')
        out['verdict'] = {x: y for x, y in v.items() if x != 'pass'}
        name = 'kreal_precheck.json'
    else:
        vk, vg = verdict(out, 'k64'), verdict(out, 'greedy')
        main_ = 'k64' if vk['pass'] else 'greedy' if vg['pass'] else None
        out['verdict'] = {'k': a.k, 'queries': a.queries, 'k64': vk, 'greedy': vg, 'main': main_, 'pass': main_ is not None}
        if a.pairs:
            out['verdict']['pairwise'] = verdict(out, 'kappa')
        name = 'kreal_precheck_k64.json'
    print(json.dumps(out['verdict'], indent=1), flush=True)
    json.dump(out, open(os.path.join(a.run_m, name), 'w'), indent=1)
    return 0


if __name__ == '__main__':
    sys.exit(main())
