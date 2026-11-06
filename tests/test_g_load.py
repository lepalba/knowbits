""" analysis/g_load.py (owner 05.11): the load of the name rows of G against brute force on a small table with collisions """
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from analysis import g_load as gl                                                # noqa: E402
from data.phase4.engram import NMAX, EngramKeys                                  # noqa: E402


def test_codes_of_matches_rows_of():
    g = torch.Generator().manual_seed(3)
    x = torch.randint(0, 40, (3, 50), generator=g)
    x[:, 7] = 0
    k = EngramKeys(97, seed=5, offset=11)
    codes, ok = k.codes_of(x)
    rows = k.rows_of(x)
    assert torch.equal(torch.where(ok, torch.remainder(codes, 97) + 11, torch.full_like(codes, -1)), rows)


def _brute(tokens, offsets, sources, keys, targets_ng):
    """ every n-gram of the stream by direct enumeration: (row -> set of codes), ((row, code) -> text docs) """
    by_row, tdocs = {}, {}
    codes, ok = keys.codes_of(torch.as_tensor(tokens.astype(np.int64))[None])
    codes, ok = codes[0].numpy(), ok[0].numpy()
    for t in range(len(tokens)):
        d = int(np.searchsorted(offsets, t, side='right')) - 1
        for n in range(NMAX):
            if ok[t, n]:
                c = int(codes[t, n]); r = c % keys.n_rows
                by_row.setdefault(r, set()).add(c)
                if sources[d] == 0:
                    tdocs.setdefault((r, c), set()).add(d)
    b = [sum(len(by_row.get(r, set()) - {c}) for c, r in lst) for lst in targets_ng]
    cc = [sum(len(tdocs.get((r, c), set())) for c, r in lst) for lst in targets_ng]
    return b, cc


def test_stream_loads_against_brute_force():
    rng = np.random.default_rng(1)
    docs, offsets, sources = [], [], []
    pos = 0
    for i in range(30):                                   # each document starts with its EOT (0), as mix_4a
        L = int(rng.integers(3, 12))
        d = [0] + rng.integers(1, 9, L).tolist()
        offsets.append(pos); sources.append(i % 3); docs += d; pos += len(d)
    tokens = np.array(docs, dtype=np.uint16)
    offsets, sources = np.array(offsets), np.array(sources, dtype=np.int8)
    keys = EngramKeys(13, seed=2)                         # 13 rows: collisions everywhere
    ng = []                                               # the n-grams inside the two-token names (1, 2) and (3, 4): 2 unigrams, 1 bigram
    for a_, b_ in ((1, 2), (3, 4)):
        c, o = keys.codes_of(torch.tensor([[0, a_, b_]]))
        ng.append([(int(c[0, t, n]), int(c[0, t, n]) % 13) for t in (1, 2) for n in range(NMAX) if o[0, t, n] and t - n >= 1])
    assert [len(x) for x in ng] == [3, 3]
    mask = np.zeros(13, dtype=bool)
    for lst in ng:
        for _, r in lst:
            mask[r] = True
    for chunk in (7, 25, 10 ** 6):                         # chunks at document starts: the same counts at any size
        pairs, text = gl.stream_counts(tokens, offsets, sources, keys, mask, chunk=chunk, guard_gb=0, log=lambda *_: None)
        b, cc, share, n = gl.loads_from_stream(ng, pairs, text)
        bb, bc = _brute(tokens, offsets, sources, keys, ng)
        assert b.tolist() == bb and cc.tolist() == bc and n == 6


def test_load_a_and_bins():
    groups = [['x', 'y'], ['y'], ['z'], ['x', 'z'], []]
    assert gl.load_a(groups).tolist() == [2, 1, 1, 2, 0]
    assert gl.load_a(groups, [1]).tolist() == [0, 1, 0, 0, 0]
    b, edges = gl.bins_of(np.array([0, 0, 0, 0, 1, 2, 3, 9]))
    assert b[:4].tolist() == [0, 0, 0, 0]                 # equal loads in one bin
    ok = np.array([1, 1, 1, 1, 0, 0, 1, 0], dtype=bool)
    k = gl.kappa_by_bins(ok, np.array([0, 0, 0, 0, 1, 2, 3, 9]))
    assert sum(x['n'] for x in k['bins']) == 8 and k['bins'][0]['kappa'] == 1.0
