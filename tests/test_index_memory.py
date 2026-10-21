"""
Step 4 (the INDEX notes (not in this repository) section 1.2, section 6 item 2): the index memory -- I-sum and I-att over the causal
candidates, the softmax over a variable number of candidates with a mask, the identity at the start,
and the row swap hook.
"""

import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from memory import IndexMemory                                          # noqa: E402
from model import GPT, GPTConfig                                        # noqa: E402
from textindex import candidates_reference, count_codes, doc_unique_codes, Index  # noqa: E402

EOT, V = 0, 16


def toy_index(seed=0, n_keys=40):
    rng = np.random.default_rng(seed)
    toks = rng.integers(1, V, size=3000)
    toks[rng.random(3000) < 0.1] = EOT
    codes, df = count_codes(doc_unique_codes(toks, EOT, V))
    n = codes & 3
    uni = np.flatnonzero((n == 1) & ((codes >> 2) % 3 == 0))       # every third token is a key
    rest = rng.choice(np.flatnonzero(n > 1), size=n_keys, replace=False)
    pick = np.sort(np.concatenate([uni, rest]))
    return Index(codes[pick], df[pick], V, EOT, 1, 1, 1.0)


def mem(read, index, d=24, dv=8, seed=3):
    cfg = GPTConfig(n_embd=d, memory=True, mem_kind='index', mem_index_read=read, mem_dim=dv,
                    vocab_size=V, mem_index_rows=len(index), mem_pad_id=EOT, mem_seed=seed)
    m = IndexMemory(cfg)
    m.set_index(index.codes, np.arange(len(index)) % 3)
    with torch.no_grad():
        m.w_o.weight.normal_(0, 0.5)
    return m


def batch(seed=1, B=3, T=30):
    rng = np.random.default_rng(seed)
    x = rng.integers(1, V, size=(B, T))
    x[rng.random((B, T)) < 0.1] = EOT
    return torch.tensor(x)


@pytest.mark.parametrize('read', ['sum', 'att'])
def test_the_read_is_over_the_causal_candidates_only(read):
    index = toy_index()
    m = mem(read, index)
    x = batch()
    h = torch.randn(*x.shape, 24)
    rows, mask = m.candidates(x)
    w = m.read_weights(h, rows, mask)
    for b in range(x.shape[0]):
        ref = candidates_reference(x[b].tolist(), index)
        for t in range(x.shape[1]):
            on = (w[b, t] != 0).nonzero().flatten()
            assert set(rows[b, on].tolist()) == ref[t]
            if ref[t]:
                if read == 'att':
                    assert torch.allclose(w[b, t].sum(), torch.tensor(1.0), atol=1e-5)
                else:
                    assert int(w[b, t].sum()) == len(ref[t])


def test_softmax_over_a_variable_number_of_candidates_equals_the_explicit_one():
    index = toy_index()
    m = mem('att', index)
    x = batch(2)
    h = torch.randn(*x.shape, 24)
    with torch.no_grad():
        out = m(h, x)
    from memory import rms_norm
    q = m.w_q(rms_norm(h))
    for b in range(x.shape[0]):
        ref = candidates_reference(x[b].tolist(), index)
        for t in range(x.shape[1]):
            if not ref[t]:
                assert torch.equal(out[b, t], h[b, t])       # no candidate: nothing is added
                continue
            r = torch.tensor(sorted(ref[t]))
            w = torch.softmax(m.keys[r] @ q[b, t] / np.sqrt(8), 0)
            e = w @ m.table[r]
            g = (rms_norm(h[b, t]) * rms_norm(m.w_g(e))).sum() / np.sqrt(24)
            a = torch.sigmoid(g.abs().clamp_min(1e-6).sqrt() * g.sign())
            assert torch.allclose(out[b, t], h[b, t] + a * m.w_o(e), atol=1e-5)


def test_no_nan_and_gradient_only_into_candidate_rows():
    index = toy_index()
    m = mem('att', index)
    x = torch.tensor([[EOT, EOT, EOT] + batch(4, 1, 20)[0].tolist()])
    h = torch.randn(1, 23, 24, requires_grad=True)
    m(h, x).sum().backward()
    assert torch.isfinite(h.grad).all() and torch.isfinite(m.keys.grad).all()
    rows, mask = m.candidates(x)
    used = set(rows[0][mask[0].any(0)].tolist())
    touched = set(m.table.grad.abs().sum(1).nonzero().flatten().tolist())
    assert touched <= used and touched


@pytest.mark.parametrize('read,pass_,layers', [('sum', 0, (1,)), ('att', 1, (0,))])
def test_at_the_start_the_model_is_the_model_without_memory(read, pass_, layers):
    index = toy_index()
    kw = dict(n_layer=2, n_head=2, n_embd=24, block_size=32, vocab_size=V, bias=False, dropout=0.0,
              loop_iters=3, loop_style='looplm', loop_loss='mean')
    torch.manual_seed(0)
    base = GPT(GPTConfig(**kw))
    torch.manual_seed(0)
    m = GPT(GPTConfig(**kw, memory=True, mem_kind='index', mem_index_read=read, mem_dim=8,
                      mem_index_rows=len(index), mem_pad_id=EOT, mem_pass=pass_, mem_layers=layers))
    m.memory.set_index(index.codes)
    x = batch(5, 2, 30)
    y = batch(6, 2, 30)
    _, l0 = base(x, y)
    _, l1 = m(x, y)
    assert torch.equal(l0, l1)


def test_remap_swaps_the_rows_that_are_read():
    index = toy_index()
    m = mem('sum', index)
    x = batch(7)
    h = torch.randn(*x.shape, 24)
    rows, mask = m.candidates(x)
    some = int(rows[mask.any(1)][0])
    remap = torch.arange(len(index))
    remap[some] = (some + 1) % len(index)
    m.remap = remap
    rows2, mask2 = m.candidates(x)
    assert torch.equal(mask, mask2)
    assert ((rows2 == (some + 1) % len(index)) | (rows2 == rows)).all()
    assert (rows2[rows == some] == (some + 1) % len(index)).all()


def test_per_row_remap_touches_only_its_batch_row():
    index = toy_index()
    m = mem('sum', index)
    x = batch(8, 2, 30)
    rows, mask = m.candidates(x)
    a = int(rows[0][mask[0].any(0)][0])
    src = torch.tensor([[a, -2], [-2, -2]])
    dst = torch.tensor([[(a + 1) % len(index), -2], [-2, -2]])
    m.remap = (src, dst)
    rows2, _ = m.candidates(x)
    assert torch.equal(rows2[1], rows[1])
    assert (rows2[0][rows[0] == a] == (a + 1) % len(index)).all()
    assert torch.equal(rows2[0][rows[0] != a], rows[0][rows[0] != a])


def test_recency_buckets_and_zero_bias_is_the_plain_read():
    index = toy_index()
    cfg = dict(n_embd=24, memory=True, mem_kind='index', mem_index_read='att', mem_dim=8, vocab_size=V,
               mem_index_rows=len(index), mem_pad_id=EOT, mem_seed=3)
    plain = IndexMemory(GPTConfig(**cfg))
    rec = IndexMemory(GPTConfig(**cfg, mem_index_recency=True))
    plain.set_index(index.codes)
    rec.set_index(index.codes)
    rec.load_state_dict(plain.state_dict(), strict=False)
    with torch.no_grad():
        plain.w_o.weight.normal_(0, 0.5)
        rec.w_o.weight.copy_(plain.w_o.weight)
    x = batch(9)
    h = torch.randn(*x.shape, 24)
    assert torch.allclose(plain(h, x), rec(h, x))                       # b = 0: the same read
    with torch.no_grad():
        rec.rec_bias.copy_(torch.arange(8, dtype=torch.float))
    b = rec.recency_bias(40, 40 * 3, 'cpu').detach()
    ages = {0: 0, 1: 1, 2: 2, 3: 3, 4: 3, 5: 4, 8: 4, 9: 5, 16: 5, 17: 6, 32: 6, 33: 7, 39: 7}
    for age, k in ages.items():
        assert float(b[age, 0]) == k                                     # event 0 ends at position 0
    rec(h, x).sum().backward()
    assert rec.rec_bias.grad is not None and rec.rec_bias.grad.abs().sum() > 0
