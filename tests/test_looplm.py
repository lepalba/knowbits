"""
LoopLM (the REVISION_2909 notes (not in this repository), section 2): h_0 = emb, the same stack applied T times, no
input injection, no step embeddings, no norms per iteration. The only unshared parameters
are emb, lm_head and ln_f.

The audit of 29.09 found that the phase-3 loop was a different object (recurrent-depth: input
injected before every pass, a LayerNorm pair per iteration). Both live in the code now; these
tests pin that 'looplm' is exactly the spec, by composing the passes by hand.
"""

import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from model import GPT, GPTConfig          # noqa: E402

TINY = dict(n_layer=2, n_head=2, n_embd=32, block_size=16, vocab_size=48,
            bias=False, dropout=0.0)


def build(**over):
    torch.manual_seed(1337)
    return GPT(GPTConfig(**dict(TINY, **over))).eval()


def tokens(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, TINY['vocab_size'], (2, TINY['block_size']), generator=g)


def by_hand(m, idx, passes, memory=False):
    """ The spec, written out: h = emb; h = Block^N(h) T times; logits = lm_head(ln_f(h)). """
    t = idx.size(1)
    h = m.transformer.wte(idx) + m.transformer.wpe(torch.arange(t))
    for k in range(passes):
        for i, block in enumerate(m.transformer.h):
            h = block(h)
            if memory and k == 0 and (i + 1) in m.mem_layers:
                h = m.memory(h, idx)
    return m.lm_head(m.transformer.ln_f(h)[:, [-1], :])      # the inference path: last position


def test_one_iteration_is_the_dense_model_bit_for_bit():
    x = tokens()
    dense, loop = build(), build(loop_iters=1, loop_style='looplm')
    assert torch.equal(dense(x)[0], loop(x)[0])


@pytest.mark.parametrize('T', [2, 3, 6])
def test_the_forward_is_the_stack_applied_T_times_and_nothing_else(T):
    x = tokens()
    m = build(loop_iters=T, loop_style='looplm')
    with torch.no_grad():
        torch.testing.assert_close(m(x)[0], by_hand(m, x, T), rtol=0, atol=0)


def test_no_parameter_is_added_by_the_loop():
    """ k⊗T has exactly the parameters of k⊗1, and the same state_dict keys. """
    dense, loop = build(), build(loop_iters=4, loop_style='looplm')
    assert sum(p.numel() for p in loop.parameters()) == sum(p.numel() for p in dense.parameters())
    assert list(loop.state_dict()) == list(dense.state_dict())
    for block in loop.transformer.h:
        assert not hasattr(block, 'ln_loop')


def test_the_input_is_not_injected():
    """ Against the phase-3 loop at the same weights: rdepth adds emb before pass 2,
    looplm does not, so at T = 2 they differ; the difference is exactly that injection. """
    x = tokens()
    m = build(loop_iters=2, loop_style='looplm')
    with torch.no_grad():
        h = m.transformer.wte(x) + m.transformer.wpe(torch.arange(x.size(1)))
        e = h
        for block in m.transformer.h:
            h = block(h)
        h_inj = h + e
        for block in m.transformer.h:
            h = block(h)
            h_inj = block(h_inj)
        want = m.lm_head(m.transformer.ln_f(h)[:, [-1], :])
        injected = m.lm_head(m.transformer.ln_f(h_inj)[:, [-1], :])
        got = m(x)[0]
    torch.testing.assert_close(got, want, rtol=0, atol=0)
    assert not torch.allclose(got, injected)


def test_evaluating_past_the_trained_iterations_needs_nothing_new():
    x = tokens()
    m = build(loop_iters=3, loop_style='looplm')
    with torch.no_grad():
        torch.testing.assert_close(m(x, loop_iters=4)[0], by_hand(m, x, 4),
                                   rtol=0, atol=0)
        torch.testing.assert_close(m(x, loop_iters=2)[0], by_hand(m, x, 2),
                                   rtol=0, atol=0)


def test_the_table_is_read_once_on_the_first_pass_between_blocks_1_and_2():
    """ Place (a) of the amendments of 29.09: a residual addition between layer 1 and layer 2
    of the shared stack, first pass only. """
    x = tokens()
    m = build(loop_iters=3, loop_style='looplm', memory=True, mem_params=4096,
              mem_layers=(1,))
    with torch.no_grad():
        # make the memory non-trivial, or the test cannot see where it is added
        for p in m.memory.parameters():
            p.normal_(0, 0.5)
        torch.testing.assert_close(m(x)[0], by_hand(m, x, 3, memory=True),
                                   rtol=0, atol=0)
        assert not torch.allclose(m(x)[0], by_hand(m, x, 3))


def test_rdepth_is_still_the_default_and_unchanged():
    assert GPTConfig().loop_style == 'rdepth'
    m = build(loop_iters=3)
    assert all(hasattr(b, 'ln_loop') for b in m.transformer.h)


def test_unknown_style_is_refused():
    with pytest.raises(AssertionError):
        build(loop_iters=2, loop_style='geiping')
