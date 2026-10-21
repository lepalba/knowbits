"""
Step 6 (the BIOS_RU notes (not in this repository) section 7 item 2): the alias table in the index memory (several codes -> one row) and the r1 key rule
inside the memory -- the routing of aliases, a row read once per document, the identity at the start, causality of the read.
"""

import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import wordkeys as wk                                                   # noqa: E402
from memory import IndexMemory                                          # noqa: E402
from model import GPT, GPTConfig                                        # noqa: E402
from tests.test_wordkeys import EOT, KINDS, VOCAB, decode, random_stream  # noqa: E402

V = len(VOCAB)


def r1_setup(seed=0):
    rng = np.random.default_rng(seed)
    streams = [random_stream(rng) for _ in range(40)]
    lex = wk.Lexicon.build(streams, KINDS.numpy(), decode)
    codes = set()
    for x in streams:
        _, c = wk.stream_codes(x, KINDS.numpy(), lex, EOT)
        codes |= set(c[c >= 0].tolist())
    codes = np.array(sorted(codes))
    return rng, streams, lex, codes


def mem_r1(lex, codes, code_row, rows, d=24, dv=8, seed=3):
    cfg = GPTConfig(n_embd=d, memory=True, mem_kind='index', mem_index_read='sum', mem_dim=dv, vocab_size=V,
                    mem_index_rows=rows, mem_index_codes=len(codes), mem_pad_id=EOT, mem_seed=seed, mem_key_rule='r1',
                    mem_wk_tuples=len(lex.tuple_hash), mem_wk_words=len(lex))
    m = IndexMemory(cfg)
    m.set_index(codes, np.arange(rows) % 3, code_row=code_row)
    m.set_wordkeys(KINDS.numpy(), lex.tuple_hash, lex.tuple_word)
    with torch.no_grad():
        m.w_o.weight.normal_(0, 0.5)
    return m


def test_r1_candidates_are_the_rows_of_the_word_keys_active_so_far():
    rng, streams, lex, codes = r1_setup()
    m = mem_r1(lex, codes, np.arange(len(codes)), len(codes))
    x = torch.tensor([streams[0], streams[1]])
    rows, mask = m.candidates(x)
    for b in range(2):
        c = wk.ngram_codes(x[b:b + 1], KINDS, *lex.tensors(), len(lex), EOT)[0]
        doc = np.cumsum(x[b].numpy() == EOT)
        seen = {}
        for t in range(x.shape[1]):
            if x[b, t] == EOT:
                seen = {}
            for n in range(3):
                if c[t, n] >= 0:
                    r = int(np.searchsorted(codes, int(c[t, n])))
                    seen.setdefault(r, t)
            got = set(rows[b][mask[b, t]].tolist())
            assert got == {r for r, t0 in seen.items() if doc[t0] == doc[t]}, (b, t)


def test_an_alias_reads_the_row_of_its_canonical_key_and_a_row_is_read_once():
    rng, streams, lex, codes = r1_setup(1)
    R = len(codes)
    # collapse pairs of codes onto one row: code 2k and 2k+1 -> row k
    code_row = np.arange(R) // 2
    rows = int(code_row.max()) + 1
    m = mem_r1(lex, codes, code_row, rows)
    x = torch.tensor([s for s in streams[:4]])
    r, mask = m.candidates(x)
    assert int(r.max()) < rows
    for b in range(x.shape[0]):
        for t in range(x.shape[1]):
            rr = r[b][mask[b, t]].tolist()
            assert len(rr) == len(set(rr))                                  # each row once
    # the read through aliases equals the read of a model whose table is expanded to one row per code
    m2 = mem_r1(lex, codes, np.arange(R), R)
    with torch.no_grad():
        m2.table.copy_(m.table[torch.as_tensor(code_row)])
        m2.w_g.weight.copy_(m.w_g.weight)
        m2.w_o.weight.copy_(m.w_o.weight)
    h = torch.randn(*x.shape, 24)
    # with one code per row a row reached by both its codes is read twice; compare only where that does not happen
    r2, mask2 = m2.candidates(x)
    same = torch.ones(x.shape, dtype=torch.bool)
    for b in range(x.shape[0]):
        for t in range(x.shape[1]):
            k = code_row[r2[b][mask2[b, t]].numpy()]
            same[b, t] = len(k) == len(set(k.tolist()))
    out1, out2 = m(h, x), m2(h, x)
    assert same.any() and torch.allclose(out1[same], out2[same], atol=1e-5)


def test_r1_at_the_start_the_model_is_the_model_without_memory_and_the_read_is_causal():
    rng, streams, lex, codes = r1_setup(2)
    kw = dict(n_layer=2, n_head=2, n_embd=24, block_size=64, vocab_size=V, bias=False, dropout=0.0,
              loop_iters=3, loop_style='looplm', loop_loss='mean')
    torch.manual_seed(0)
    base = GPT(GPTConfig(**kw))
    torch.manual_seed(0)
    m = GPT(GPTConfig(**kw, memory=True, mem_kind='index', mem_index_read='sum', mem_dim=8, mem_index_rows=len(codes),
                      mem_index_codes=len(codes), mem_pad_id=EOT, mem_key_rule='r1', mem_wk_tuples=len(lex.tuple_hash),
                      mem_wk_words=len(lex), mem_layers=(1,)))
    m.memory.set_index(codes)
    m.memory.set_wordkeys(KINDS.numpy(), lex.tuple_hash, lex.tuple_word)
    x = torch.tensor([streams[3][:40]])
    y = torch.tensor([streams[4][:40]])
    assert torch.equal(base(x, y)[1], m(x, y)[1])
    with torch.no_grad():
        m.memory.w_o.weight.normal_(0, 0.5)
    m.eval()
    full = m(x, x)[0]
    for t in (5, 17, 30):
        z = x.clone()
        z[0, t + 1:] = torch.tensor(rng.integers(1, V, size=40 - t - 1))
        assert torch.allclose(m(z, z)[0][0, :t + 1], full[0, :t + 1], atol=1e-5), t
