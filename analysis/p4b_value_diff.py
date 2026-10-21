"""
Phase 4b, diagnostic (е) of the owner (17.10): on the own articles of test entities (256 per bucket of the person, 1 / 2-3 / 4+, seed 1) the
per-token losses of A-std and M-std-al (memory read as in training: aliases, window 128); Δ = loss_A − loss_M by class of the predicted
token: 'value' -- tokens of occurrences of the scored values of the entity's attested attributes (find_values); 'window' -- other tokens in
(end of a mention, end + 128] of a mention of the entity (the forms winning the overlap, as in the counting); 'outside' -- the rest. The
first 1 023 tokens after EOT. Owner's expectation: Δ on values <= 2 × Δ on the window.

    python analysis/p4b_value_diff.py out/p4b_A_std out/p4b_M_std_al --build $D/phase4b --device cuda
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from analysis.p4_token_diff import load                                          # noqa: E402
from analysis.p4b_kreal_precheck import logits_fn_of                             # noqa: E402
from data.phase4b import counts                                                   # noqa: E402
from data.phase4b.wikidata import ATTRS_4B                                        # noqa: E402

GROUPS = {'1': '1', '2-3': '2-3', '4-10': '4+', '11-30': '4+', '31-100': '4+', '>100': '4+'}
CLASSES = ('value', 'window', 'outside')
WINDOW = 128


def span_end(wt, i, n, T):
    """ the token range [start, end) of words i .. i+n-1 """
    return wt[i], (wt[i + n] if i + n < len(wt) else T)


def classify(words, wt, T, matcher, entity, values, window=WINDOW):
    """ -> class per token index (0 value, 1 window, 2 outside) of a T-token text """
    cls = np.full(T, 2, dtype=np.int8)
    kept, _ = counts.longest_wins(matcher.find_forms(words))
    for i, n, p in kept:
        if p == entity:
            _, e = span_end(wt, i, n, T)
            cls[e:min(T, e + window)] = 1
    for i, n, vs in matcher.find_values(words):
        if any(v in values for v in vs):
            s, e = span_end(wt, i, n, T)
            cls[s:e] = 0
    return cls


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_a')
    ap.add_argument('run_m')
    ap.add_argument('--build', required=True)
    ap.add_argument('--raw', default=None)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--per-bucket', type=int, default=256)
    ap.add_argument('--block', type=int, default=1024)
    a = ap.parse_args(argv)
    sys.path.insert(0, os.path.join(ROOT, 'executables', 'python'))
    import p4b_build as b
    from data.phase4.loader import Keys
    from data.phase4.tokenizer import P4Tokenizer
    raw = a.raw or os.path.join(a.build, 'raw')
    fm = pickle.load(open(os.path.join(a.build, 'forms.pkl'), 'rb'))
    c = pickle.load(open(os.path.join(a.build, 'counts.pkl'), 'rb'))
    sp = json.load(open(os.path.join(a.build, 'split.json')))
    ent = json.load(open(os.path.join(a.build, 'entities.json')))
    scan = dict(np.load(os.path.join(a.build, 'scan.npz')))
    tok = P4Tokenizer(os.path.join(a.build, 'tokenizer_16k.json'))
    matcher = counts.HashedMatcher(fm['stand'], fm['hubs'], fm['value_forms'], others=fm['others'])
    groups = {}
    for e in sp['test']:
        s = fm['scored'][e]
        g = GROUPS[counts.bucket(max(c.n_fact.get((e, x), 0) for x in ATTRS_4B if s[x] is not None))]
        groups.setdefault(g, []).append(e)
    rng = np.random.default_rng(1)
    pick = {g: sorted(rng.choice(sorted(es), size=min(a.per_bucket, len(es)), replace=False).tolist()) for g, es in sorted(groups.items())}
    paths = b.parquets(raw)
    by_file = {}
    for g, es in pick.items():
        for e in es:
            gi = int(ent[e])
            by_file.setdefault(int(scan['fidx'][gi]), []).append((int(scan['row'][gi]), e, g))
    docs = []
    for k, items in sorted(by_file.items()):
        rows = {r: (e, g) for r, e, g in items}
        for r, _, text in b.read_rows(paths[k], sorted(rows)):
            e, g = rows[r]
            enc = tok.tk.encode(text, add_special_tokens=False)
            ids = enc.ids[:a.block - 1]
            w, wt = counts.words_of(text, enc.offsets)
            vals = {v for v in fm['scored'][e].values() if v is not None}
            cls = classify(w, wt, len(enc.ids), matcher, e, vals)[:a.block - 1]
            docs.append({'e': e, 'g': g, 'ids': [tok.eot_id] + ids, 'cls': cls})
    losses = {}
    for arm, run in (('A', a.run_a), ('M', a.run_m)):
        model, cfg, rows_fn = load(run, a.device)
        keys = Keys(os.path.join(a.build, 'mix'), index=cfg.get('mem_index', 'index_r1.npz'), window=cfg.get('mem_window', 0),
                    alias=cfg.get('mem_alias', '')) if rows_fn is not None else None
        f = logits_fn_of(model, keys, rows_fn, a.device)
        out = []
        for d in docs:
            x = torch.tensor([d['ids']], dtype=torch.long)
            lg = f(x)
            out.append(F.cross_entropy(lg[0, :-1].float(), x[0, 1:].to(lg.device), reduction='none').cpu().numpy())
        losses[arm] = out
        del model
    res = {'per_bucket': a.per_bucket, 'by_bucket': {}}
    for g in ('1', '2-3', '4+'):
        dl = [(la - lm, d['cls']) for la, lm, d in zip(losses['A'], losses['M'], docs) if d['g'] == g]
        if not dl:
            continue
        delta = np.concatenate([x for x, _ in dl])
        cl = np.concatenate([cc for _, cc in dl])                  # class of the predicted token t+1 = cls[t] of the text (EOT shifted)
        tot = delta.sum()
        cell = {'articles': len(dl), 'tokens': int(len(delta)), 'delta_mean_all': float(delta.mean())}
        for i, nm in enumerate(CLASSES):
            m = cl == i
            cell[nm] = {'n': int(m.sum()), 'delta_mean': float(delta[m].mean()) if m.any() else None,
                        'delta_share': float(delta[m].sum() / tot) if tot else None}
        v, wdw = cell['value']['delta_mean'], cell['window']['delta_mean']
        cell['value_le_2x_window'] = None if v is None or wdw is None else bool(v <= 2 * wdw)
        res['by_bucket'][g] = cell
        print(f"корзина {g:>3}: статей {cell['articles']}, токенов {cell['tokens']}; Δ средн. {cell['delta_mean_all']:+.4f}; "
              + '; '.join(f"{nm} n {cell[nm]['n']} Δ {cell[nm]['delta_mean']:+.4f}" for nm in CLASSES if cell[nm]['n'])
              + f"; значения ≤ 2 × окна — {cell['value_le_2x_window']}", flush=True)
    json.dump(res, open(os.path.join(a.run_m, 'value_diff.json'), 'w'), indent=1)
    return 0


if __name__ == '__main__':
    sys.exit(main())
