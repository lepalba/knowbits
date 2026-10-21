"""
The per-pass loss of LoopLM (the REVISION_2909 notes (not in this repository), section 2): the shared ln_f + lm_head
read the state after every pass, the loss is the mean of L_1..L_T, the gradient runs
through every pass.

The audit of 29.09 found that the looped arm of phase 3 was supervised after the last pass
only. These tests pin what the new mode is: the same trajectory, read out T times -- so
L_t must equal the loss of the same weights run for exactly t passes, and the gradient of
the mean must be the gradient of the average of those T separate losses.
"""

import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from model import GPT, GPTConfig          # noqa: E402
from flops import flops_per_token         # noqa: E402

TINY = dict(n_layer=2, n_head=2, n_embd=32, block_size=16, vocab_size=48,
            bias=False, dropout=0.0)


def build(**over):
    torch.manual_seed(1337)
    return GPT(GPTConfig(**dict(TINY, **over)))


def batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, TINY['vocab_size'], (3, TINY['block_size']), generator=g)
    y = torch.randint(0, TINY['vocab_size'], (3, TINY['block_size']), generator=g)
    y[:, :5] = -1                                   # ignored positions stay ignored per pass
    return x, y


def test_at_one_iteration_mean_is_last_bit_for_bit():
    x, y = batch()
    a = build(loop_iters=1, loop_loss='last').eval()
    b = build(loop_iters=1, loop_loss='mean').eval()
    la, lb = a(x, y)[1], b(x, y)[1]
    assert torch.equal(la, lb)


def test_last_mode_is_untouched_by_the_new_flag():
    """ The phase-3 loop must still train exactly as it did: default 'last'. """
    x, y = batch()
    ref = build(loop_iters=3).eval()
    new = build(loop_iters=3, loop_loss='last').eval()
    assert torch.equal(ref(x, y)[1], new(x, y)[1])
    assert GPTConfig().loop_loss == 'last'


@pytest.mark.parametrize('style_kw', [{}, {'loop_style': 'looplm'}])
def test_each_pass_loss_is_the_loss_of_that_many_passes(style_kw):
    try:
        m = build(loop_iters=3, loop_loss='mean', **style_kw).eval()
    except TypeError:
        pytest.skip('loop_style not implemented yet')
    x, y = batch()
    _, loss, per_pass = m(x, y, return_iter_losses=True)
    assert per_pass.shape == (3,)
    m.config.loop_loss = 'last'
    for t in range(1, 4):
        lt = m(x, y, loop_iters=t)[1]
        torch.testing.assert_close(per_pass[t - 1], lt.detach(), rtol=0, atol=1e-6)
    torch.testing.assert_close(loss.detach(), per_pass.mean(), rtol=0, atol=1e-6)


def test_the_gradient_is_that_of_the_mean_of_separate_losses():
    """ No detach, no truncation: d(mean L_t) equals the average of dL_t computed one by
    one, for every parameter -- which also means L_1 reaches the embeddings. """
    x, y = batch()
    m = build(loop_iters=3, loop_loss='mean')
    m.zero_grad()
    m(x, y)[1].backward()
    g_mean = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}

    m.config.loop_loss = 'last'
    m.zero_grad()
    sum(m(x, y, loop_iters=t)[1] for t in range(1, 4)).div(3).backward()
    for n, p in m.named_parameters():
        if p.grad is None:
            assert n not in g_mean
            continue
        torch.testing.assert_close(g_mean[n], p.grad, rtol=1e-5, atol=1e-7, msg=n)


def test_the_first_pass_loss_alone_reaches_the_embeddings():
    x, y = batch()
    m = build(loop_iters=3, loop_loss='mean')
    m.config.loop_loss = 'last'
    m(x, y, loop_iters=1)[1].backward()
    assert m.transformer.wte.weight.grad.abs().sum() > 0


def test_last_mode_returns_only_the_final_loss_for_the_log():
    x, y = batch()
    m = build(loop_iters=3, loop_loss='last').eval()
    _, loss, per_pass = m(x, y, return_iter_losses=True)
    assert per_pass.shape == (1,) and torch.equal(per_pass[0], loss.detach())


def test_inference_path_is_unchanged():
    x, _ = batch()
    a = build(loop_iters=3, loop_loss='last').eval()
    b = build(loop_iters=3, loop_loss='mean').eval()
    assert torch.equal(a(x)[0], b(x)[0])


def test_flops_count_the_lm_head_once_per_pass():
    last = build(loop_iters=3, loop_loss='last')
    mean = build(loop_iters=3, loop_loss='mean')
    head = 6 * TINY['n_embd'] * TINY['vocab_size']
    assert flops_per_token(mean) - flops_per_token(last) == 2 * head
