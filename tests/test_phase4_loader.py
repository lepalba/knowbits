"""
data/phase4/loader.py: the loader's events give exactly the causal candidate mask of the memory's own stage 1
(textindex.candidates_torch with the R1 hashed codes) -- same rows, same mask, first occurrence of a row per document; localize
re-indexes the events into the unique rows; the stream's micro-batches are consecutive rows with shifted targets.
"""

import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

pytest.importorskip('tokenizers')
pa = pytest.importorskip('pyarrow')
import pyarrow.parquet as pq                                            # noqa: E402

import wordkeys as wk                                                   # noqa: E402
from data.phase4 import index, mix                                       # noqa: E402
from data.phase4.loader import Keys, Stream, localize                    # noqa: E402
from data.phase4.stand import Stand, write_people                        # noqa: E402
from data.phase4.tokenizer import train                                  # noqa: E402
from textindex import candidates_torch                                   # noqa: E402


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('p4')
    texts = [f'Document {i} says that the Amazon River and photosynthesis matter; the river is long.' for i in range(400)]
    pq.write_table(pa.table({'text': texts}), str(tmp / 't.parquet'))
    write_people(str(tmp / 'stand'), ((10, 60), (30, 40)))
    s = Stand(str(tmp / 'stand'))
    train(texts + [t for _, _, t in list(s.bios())[:300]], str(tmp / 'tok.json'), vocab=700)
    mix.main(['--stand', str(tmp / 'stand'), '--tokenizer', str(tmp / 'tok.json'), '--text', str(tmp / 't.parquet'),
              '--text-tokens', '3000', '--val-tokens', '200', '--n-eval', '20', '--out', str(tmp / 'mix')])
    index.main([str(tmp / 'mix'), '--stand', str(tmp / 'stand'), '--tokenizer', str(tmp / 'tok.json'), '--workers', '2',
                '--chunk-tokens', '20000'])
    return tmp


def test_events_equal_stage1(built):
    keys = Keys(str(built / 'mix'))
    st = Stream(str(built / 'mix'), 128, 4)
    x, y = st.micro(1)
    assert torch.equal(x[:, 1:], y[:, :-1])
    ev_row, ev_pos, ev_end = keys.events(x)
    assert ev_end is None
    c = wk.ngram_codes(x, keys.kinds, keys.lex_hash, keys.lex_id, keys.W, 0, keys.nmax, hashed=True)
    rows, mask = candidates_torch(x, keys.codes, 0, 10 ** 6, keys.nmax, c=c)
    T = x.shape[1]
    doc = (x == 0).long().cumsum(1)
    t = torch.arange(T)
    ev_doc = doc.gather(1, ev_pos.clamp_min(0))
    m2 = (ev_row >= 0)[:, None, :] & (ev_pos[:, None, :] <= t[None, :, None]) & (ev_doc[:, None, :] == doc[:, :, None])
    assert torch.equal(mask, m2) and mask.any()
    assert torch.equal(torch.where(mask.any(1), rows, -1), torch.where(m2.any(1), ev_row, -1))
    u, loc = localize(ev_row)
    assert torch.equal(u[loc[ev_row >= 0]], ev_row[ev_row >= 0])


def test_cand_stats(built):
    from data.phase4 import cand_stats
    cand_stats.main([str(built / 'mix'), '--rows', '6', '--block', '64'])
    import json
    out = json.load(open(built / 'mix' / 'index_r1_cand.json'))
    assert out['bioS']['positions'] + out['text']['positions'] == 6 * 64
    assert abs(sum(out['activations_by_class'].values()) - 1) < 1e-6 or sum(out['activations_by_class'].values()) <= 1



def brute(x, keys, W):
    """ the definition: rows with an occurrence activated in (t - W, t] in t's document """
    c = wk.ngram_codes(x, keys.kinds, keys.lex_hash, keys.lex_id, keys.W, 0, keys.nmax, hashed=True)[0]
    at = torch.searchsorted(keys.codes, c.clamp_min(0)).clamp_max(keys.n_rows - 1)
    rows = torch.where((c >= 0) & (keys.codes[at] == c), at, torch.full_like(at, -1))
    doc = (x[0] == 0).long().cumsum(0)
    T = x.shape[1]
    out = []
    for t in range(T):
        lo = max(0, t - W + 1) if W else 0
        sel = rows[lo:t + 1][doc[lo:t + 1] == doc[t]]
        out.append(frozenset(int(r) for r in sel.flatten().tolist() if r >= 0))
    return out


def test_window(built):
    from data.phase4.cand_stats import cand_sets
    st = Stream(str(built / 'mix'), 128, 1)
    for W in (8, 128):
        keys = Keys(str(built / 'mix'), window=W)
        for r in (0, 3, 7):
            x, _ = st.micro(r)
            ev = keys.events(x)
            assert cand_sets(x, *ev) == brute(x, keys, W)
            # the module's own stage 1 with the window gives the same mask as the loader's events
            c = wk.ngram_codes(x, keys.kinds, keys.lex_hash, keys.lex_id, keys.W, 0, keys.nmax, hashed=True)
            rows, mask = candidates_torch(x, keys.codes, 0, 10 ** 6, keys.nmax, c=c, window=W)
            sets = [frozenset(rows[0][mask[0, t]].tolist()) for t in range(x.shape[1])]
            assert sets == cand_sets(x, *ev)
    # documents shorter than W: with the window and without -- the same sets (the owner's test on bioS)
    k0, k1 = Keys(str(built / 'mix')), Keys(str(built / 'mix'), window=128)
    x, _ = st.micro(5)
    assert cand_sets(x, *k0.events(x)) == cand_sets(x, *k1.events(x)) or (x == 0).sum() < 2
