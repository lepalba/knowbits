"""
Arms C and D of phase 3 (the PHASE3 notes (not in this repository)): the loop plus the memory.

The two arms differ by one thing only -- how often the table is read. Arm C reads it once,
on the first pass, because the address is a token n-gram and re-reading returns the same
vector; arm D reads it on every pass with its own gate and conv per pass, so it can learn
*when* to trust what it already has. Before this file the code did neither: the memory ran
on every pass with one shared gate, which is arm D without the per-pass gate and arm C with
the wrong number of reads, and the two arms would have been the same run twice.

What is pinned here: the number of reads per arm, that arm C is untouched (same modules,
same forward, same state_dict as before the flag existed), that arm D starts from arm C bit
for bit, and that the parameters arm D adds stay inside the budget the spec gives it.
"""

import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from flops import budget_summary                     # noqa: E402
from model import GPT, GPTConfig                     # noqa: E402

TINY = dict(n_layer=2, n_head=2, n_embd=64, block_size=32, vocab_size=64,
            bias=False, dropout=0.0, memory=True, mem_params=8192, mem_dim=32,
            mem_heads=2, mem_layers=(1,))


def build(**over):
    torch.manual_seed(1337)
    return GPT(GPTConfig(**dict(TINY, **over))).eval()


def tokens(b=2, t=None):
    t = t or TINY['block_size']
    return torch.randint(TINY['vocab_size'], (b, t),
                         generator=torch.Generator().manual_seed(0))


def count_reads(model, x, **kw):
    """ How many times the memory module actually ran on one forward. """
    n = []
    h = model.memory.register_forward_hook(lambda *a: n.append(1))
    try:
        with torch.no_grad():
            model(x, None, **kw)
    finally:
        h.remove()
    return len(n)


def test_arm_c_reads_the_table_once_and_arm_d_on_every_pass():
    assert count_reads(build(loop_iters=3), tokens()) == 1
    assert count_reads(build(loop_iters=3, mem_reread=True), tokens()) == 3


def test_at_one_iteration_the_two_arms_are_the_same_model_bit_for_bit():
    """ mix_L2 of phase 1 is arm C at one iteration; the flag may not move it. """
    c, d = build(loop_iters=1), build(loop_iters=1, mem_reread=True)
    x = tokens()
    with torch.no_grad():
        a, _ = c(x, None)
        b, _ = d(x, None)
    assert torch.equal(a, b)
    assert set(c.state_dict()) == set(d.state_dict())


def test_arm_c_builds_nothing_the_flag_did_not_exist_for():
    """ Arm C must stay the model phase 1 measured: no extra convs, no gate shift. """
    c = build(loop_iters=3)
    assert not hasattr(c.memory, 'conv_loop') and not hasattr(c.memory, 'gate_bias')
    plain = build(loop_iters=1)
    extra = set(c.state_dict()) - set(plain.state_dict())
    assert all('ln_loop' in k for k in extra), sorted(extra)


def test_arm_d_starts_from_arm_c_bit_for_bit():
    """ conv zero-initialised on every pass and the gate shift at zero, so the extra reads
    contribute exactly nothing at step 0 -- the same rule that makes a memory run start from
    the dense model (tests/test_memory.py). """
    c, d = build(loop_iters=3), build(loop_iters=3, mem_reread=True)
    x = tokens()
    with torch.no_grad():
        a, _ = c(x, None)
        b, _ = d(x, None)
    assert torch.equal(a, b)


def test_arm_d_gives_every_pass_its_own_gate_and_conv():
    d = build(loop_iters=3, mem_reread=True)
    convs = [d.memory.conv] + list(d.memory.conv_loop)
    assert len({id(m) for m in convs}) == 3
    assert d.memory.gate_bias.numel() == 3
    assert torch.equal(d.memory.gate_bias, torch.zeros(3))


def test_arm_d_diverges_from_arm_c_once_the_convs_are_not_zero():
    """ The mirror of the test above: if the extra reads could never matter, arm D would be
    arm C under a different name and the comparison D >= C would be empty. """
    d = build(loop_iters=3, mem_reread=True)
    c = build(loop_iters=3)
    with torch.no_grad():
        for m in [d.memory.conv] + list(d.memory.conv_loop):
            torch.nn.init.normal_(m.weight, std=0.1)
        c.memory.conv.weight.copy_(d.memory.conv.weight)
    x = tokens()
    with torch.no_grad():
        a, _ = c(x, None)
        b, _ = d(x, None)
    assert not torch.equal(a, b)


def test_past_the_trained_iterations_the_last_gate_and_conv_are_reused():
    """ Arms are evaluated at 2 and 4 iterations as well (the PHASE3 notes (not in this repository)); there is no
    fourth conv, and inventing one would be inventing parameters. """
    d = build(loop_iters=3, mem_reread=True)
    x = tokens(1, 8)
    with torch.no_grad():
        for k in (1, 2, 3, 4, 7):
            assert torch.isfinite(d(x, None, loop_iters=k)[0]).all()
    assert count_reads(d, x, loop_iters=4) == 4


def test_the_extra_parameters_of_arm_d_stay_inside_its_budget():
    """ The gate carries no weights of its own, so 'its own gate per pass' is a shift, not a
    projection: at d=128 that is 1027 parameters against 1.18M, while a projection per pass
    would have been 131K and arm D would no longer be at equal parameters with arm C. """
    c, d = build(loop_iters=3), build(loop_iters=3, mem_reread=True)
    n_c = sum(p.numel() for p in c.parameters())
    n_d = sum(p.numel() for p in d.parameters())
    conv = c.memory.conv.weight.numel()
    assert n_d - n_c == 2 * conv + 3
    assert (n_d - n_c) / n_c < 0.01


def test_flops_count_one_lookup_for_arm_c_and_three_for_arm_d():
    """ Paying three times for a lookup arm C does once would put the arms at different
    FLOPs on paper while the machine did the same work. """
    c, d = build(loop_iters=3), build(loop_iters=3, mem_reread=True)
    sc, sd = budget_summary(c), budget_summary(d)
    assert sd['flops_memory'] == 3 * sc['flops_memory']
    assert sd['flops_per_token'] - sc['flops_per_token'] == 2 * sc['flops_memory']


@pytest.mark.parametrize('reread', [False, True])
def test_the_arms_train_a_step_and_the_new_parameters_get_gradients(reread):
    torch.manual_seed(0)
    m = GPT(GPTConfig(**dict(TINY, loop_iters=3, mem_reread=reread)))
    x = tokens()
    _, loss = m(x, x)
    loss.backward()
    for n, p in m.named_parameters():
        if 'conv' in n or 'gate_bias' in n:
            assert p.grad is not None and torch.isfinite(p.grad).all(), n
