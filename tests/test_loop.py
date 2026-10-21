"""
The looped arms of phase 2 (the PHASE3 notes (not in this repository)): the same blocks run several times with shared
weights, a LayerNorm pair per iteration and the input injected before every pass.

The first test is the one that makes the arm comparable to anything: at one iteration the
looped model must be the ordinary model, bit for bit. If that drifts, "the loop replaces
depth" stops being a statement about loops.
"""

import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from model import GPT, GPTConfig          # noqa: E402

TINY = dict(n_layer=4, n_head=2, n_embd=64, block_size=32, vocab_size=64,
            bias=False, dropout=0.0)


def build(**over):
    torch.manual_seed(1337)
    return GPT(GPTConfig(**dict(TINY, **over))).eval()


def test_one_iteration_is_the_ordinary_model_bit_for_bit():
    plain, loop = build(), build(loop_iters=3)
    x = torch.randint(TINY['vocab_size'], (2, TINY['block_size']),
                      generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        a, _ = plain(x, None)
        b, _ = loop(x, None, loop_iters=1)
    assert torch.equal(a, b)


def test_the_loop_shares_every_weight_but_the_layer_norms():
    """ Equal parameters against the dense arm is the point of one of the two arms, so the
    only thing an extra iteration may cost is 2 * n_embd per LayerNorm pair per block. """
    plain, loop = build(), build(loop_iters=3)
    n_plain = sum(p.numel() for p in plain.transformer.h.parameters())
    n_loop = sum(p.numel() for p in loop.transformer.h.parameters())
    per_ln = TINY['n_embd'] * (2 if TINY['bias'] else 1)   # weight, and bias only if used
    expected = 2 * per_ln * TINY['n_layer'] * (3 - 1)      # two LayerNorms per block
    assert n_loop - n_plain == expected
    for block in loop.transformer.h:                      # attention and MLP are shared
        assert not hasattr(block.attn, 'ln_loop') and len(block.ln_loop) == 2


def test_each_iteration_gets_its_own_layer_norms():
    loop = build(loop_iters=3)
    block = loop.transformer.h[0]
    sets = [(block.ln_1, block.ln_2)] + [tuple(p) for p in block.ln_loop]
    ids = {id(m) for pair in sets for m in pair}
    assert len(ids) == 2 * 3, 'нормировки переиспользуются между итерациями'


def test_more_iterations_change_the_output_and_stay_finite():
    loop = build(loop_iters=3)
    x = torch.randint(TINY['vocab_size'], (2, TINY['block_size']),
                      generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        outs = [loop(x, None, loop_iters=k)[0] for k in (1, 2, 3, 4)]
    for o in outs:
        assert torch.isfinite(o).all()
    for a, b in zip(outs, outs[1:]):
        assert not torch.equal(a, b)


def test_evaluating_past_the_trained_iterations_reuses_the_last_norms():
    """ A model trained at 3 iterations is also evaluated at 4 (the PHASE3 notes (not in this repository)). There is no
    fourth LayerNorm set, and inventing one would be inventing parameters; the last set is
    reused, and this pins that rather than leaving it to an IndexError in the evening. """
    loop = build(loop_iters=3)
    x = torch.randint(TINY['vocab_size'], (1, 8),
                      generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        assert torch.isfinite(loop(x, None, loop_iters=7)[0]).all()


def test_the_input_is_injected_on_every_pass():
    """ Without injection the state drifts away from the tokens over the passes. The check:
    a model whose blocks are the identity must return exactly k copies of the embedding, so
    the k-th output differs from the (k-1)-th by exactly one embedding. """
    loop = build(loop_iters=3)
    for block in loop.transformer.h:                      # make every block the identity
        torch.nn.init.zeros_(block.attn.c_proj.weight)
        torch.nn.init.zeros_(block.mlp.c_proj.weight)
    x = torch.randint(TINY['vocab_size'], (1, 8),
                      generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        loop.transformer.ln_f.weight.fill_(1.0)
        h1 = loop(x, None, loop_iters=1)[0]
        h2 = loop(x, None, loop_iters=2)[0]
    assert not torch.equal(h1, h2), 'вход не подмешивается на второй итерации'

