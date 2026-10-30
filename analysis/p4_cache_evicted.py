"""
Arm M-std-cache (owner 28.10, journal 2026-10-28 16:44, expectation 5): the record «the share of entities E = 10 whose row was evicted before
its promotion». The online state at the end of the run (online_state.npz of train_p4, data/phase4/online_index.OnlineIndex.save) against
the name keys of every person of the stand.

    name keys    the keys of the online candidate shapes (data/phase4/index.keys_of, shape >= 0: ENTITY n <= 3, LOWER n <= 2) activated
                 inside the name -- EOT + name + ' was', as index.stand_codes (a key spanning into ' was' never activates); hashed codes,
                 as the online counter
    evicted      a name key in `ever_evicted` (a temporary row evicted at least once before the key's promotion, by window or by capacity)
    per class E  the share of people with >= 1 evicted name key (the record), the mean share of evicted name keys per person; at the end of
                 the run: the share with every name key permanent, with >= 1 name key hub, with >= 1 name key never promoted; QA / bio-only
                 apart

    python analysis/p4_cache_evicted.py out/p4_M_std_cache          # -> <run>/cache_evicted.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import wordkeys as wk                                                   # noqa: E402
from data.phase4.index import keys_of                                   # noqa: E402


def name_keys(s, tok, mix_dir, chunk=4096):
    """ -> list (per person of the stand) of the unique codes of its name keys """
    import torch
    z = np.load(os.path.join(mix_dir, 'index_r1.npz'))
    lexz = np.load(os.path.join(mix_dir, 'index_r1_lex.npz'))
    lex = wk.Lexicon.load(os.path.join(mix_dir, 'index_r1_lex.npz'))
    lex_t, W = lex.tensors(), len(lex)
    wcls_t = torch.as_tensor(lexz['wcls'].astype(np.int64))
    kinds_t = torch.as_tensor(z['kinds'], dtype=torch.long)
    follow = tok.encode(' was')
    out = []
    for i in range(0, len(s.people), chunk):
        ids, start = [], []
        for p in s.people[i:i + chunk]:
            start.append(len(ids))
            ids += [0] + tok.encode(' ' + p.name) + follow
        pos, code, shape = keys_of(torch.as_tensor(np.array(ids, dtype=np.int64))[None, :], lex_t, W, wcls_t, kinds_t)
        keep = shape >= 0
        who = np.searchsorted(np.array(start), pos[keep], side='right') - 1
        code = code[keep]
        for j in range(len(start)):
            out.append(np.unique(code[who == j]))
    return out


def summarize(keys, st):
    if len(keys) == 0:
        return {'n': 0}
    ev, perm, hub = (np.asarray(st[k], dtype=np.int64) for k in ('ever_evicted', 'perm_codes', 'hub'))
    n_keys = np.array([len(k) for k in keys])
    flat = np.concatenate(keys) if len(keys) else np.zeros(0, dtype=np.int64)
    owner = np.repeat(np.arange(len(keys)), n_keys)

    def f(arr):                                   # one isin over all the people's keys, then counted per person
        return np.bincount(owner, weights=np.isin(flat, arr), minlength=len(keys)).astype(np.int64)
    n_ev, n_perm, n_hub = f(ev), f(perm), f(hub)
    has = n_keys > 0
    return {'n': len(keys), 'no_name_keys': int((~has).sum()), 'name_keys_mean': float(n_keys.mean()),
            'evicted_any_share': float((n_ev > 0).mean()), 'evicted_any': int((n_ev > 0).sum()),
            'evicted_keys_share_mean': float((n_ev[has] / n_keys[has]).mean()) if has.any() else None,
            'all_permanent_share': float((has & (n_perm == n_keys)).mean()), 'hub_any_share': float((n_hub > 0).mean()),
            'not_promoted_any_share': float((n_perm < n_keys).mean())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--out', default=None, help='default <run>/cache_evicted.json')
    a = ap.parse_args(argv)
    from data.phase4.evaluate import stand_of
    from data.phase4.tokenizer import P4Tokenizer
    root = os.environ.get('KNOWBITS_DATA_ROOT', 'data')
    cfg = json.load(open(os.path.join(a.run, 'config.json')))
    assert cfg.get('mem_keys') == 'online', 'not an arm with the online admission'
    mix = os.path.join(root, cfg['mix_dir'])
    tok = P4Tokenizer(os.path.join(root, cfg['tokenizer']))
    s = stand_of(mix)
    st = np.load(os.path.join(a.run, 'online_state.npz'))
    keys = name_keys(s, tok, mix)
    res = {'run': os.path.basename(os.path.normpath(a.run)), 'people': len(keys), 'ever_evicted_keys': int(len(st['ever_evicted'])),
           'name_keys_distinct': int(len(np.unique(np.concatenate(keys)))) if keys else 0, 'by_class': {}}
    for e in s.classes():
        res['by_class'][str(e)] = {part or 'all': summarize([keys[k] for k in s.members(e, part)], st) for part in (None, 'qa', 'bio')}
    json.dump(res, open(a.out or os.path.join(a.run, 'cache_evicted.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps({e: {p: {k: v.get(k) for k in ('n', 'evicted_any', 'evicted_any_share')} for p, v in r.items()}
                      for e, r in res['by_class'].items()}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
