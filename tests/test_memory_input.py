"""
The table of the revision (REVISION_2909 section 4.1, amendments of 29.09): gate as before,
W_V = 0, no conv, K = 2 heads per n-gram order, lr x5 and no weight decay for the rows,
the parameter budget of arm B. The phase 1-3 module stays the default, untouched.
"""

import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from model import GPT, GPTConfig          # noqa: E402
from flops import flops_per_token, memory_params   # noqa: E402

TINY = dict(n_layer=3, n_head=2, n_embd=32, block_size=16, vocab_size=64,
            bias=False, dropout=0.0)
REV = dict(memory=True, mem_params=8192, mem_heads=2, mem_dim=64, mem_layers=(1,),
           mem_conv=False)


def build(**over):
    torch.manual_seed(1337)
    return GPT(GPTConfig(**dict(TINY, **over)))


def batch():
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, TINY['vocab_size'], (2, TINY['block_size']), generator=g)
    y = torch.randint(0, TINY['vocab_size'], (2, TINY['block_size']), generator=g)
    return x, y


def test_the_revision_table_is_the_identity_at_step_zero():
    x, y = batch()
    dense, mem = build().eval(), build(**REV).eval()
    assert torch.equal(dense(x, y)[0], mem(x, y)[0])


def test_at_step_zero_only_w_v_gets_a_gradient_from_the_memory():
    """ With W_V = 0 the value path is closed: the table and W_K see zero gradient, W_V a
    non-zero one -- the opposite of the conv variant, where only the conv moves first. """
    x, y = batch()
    m = build(**REV)
    m(x, y)[1].backward()
    mem = m.memory
    assert mem.w_v.weight.grad.abs().sum() > 0
    assert mem.w_k.weight.grad.abs().sum() == 0
    assert mem.table.grad.abs().sum() == 0
    old = build(**dict(REV, mem_conv=True))
    old(x, y)[1].backward()
    assert old.memory.w_v.weight.grad.abs().sum() == 0
    assert old.memory.conv.weight.grad.abs().sum() > 0


def test_after_one_step_the_rows_learn():
    x, y = batch()
    m = build(**REV)
    opt = m.configure_optimizers(0.1, 1e-2, (0.9, 0.95), 'cpu')
    m(x, y)[1].backward()
    opt.step()
    opt.zero_grad()
    m(x, y)[1].backward()
    assert m.memory.table.grad.abs().sum() > 0


def test_no_conv_is_built_and_the_rest_is_the_same_module():
    m = build(**REV)
    assert not hasattr(m.memory, 'conv')
    assert len(m.memory.specs) == 4                       # n in {2, 3} x K = 2
    keys = {k for k in m.state_dict() if k.startswith('memory.')}
    assert keys == {'memory.sizes', 'memory.offsets', 'memory.mult', 'memory.bias',
                    'memory.table', 'memory.w_k.weight', 'memory.w_v.weight'}


def test_the_rows_keep_their_own_group_lr_x5_no_decay():
    m = build(**REV)
    opt = m.configure_optimizers(0.1, 1e-3, (0.9, 0.95), 'cpu')
    groups = [g for g in opt.param_groups if any(p is m.memory.table for p in g['params'])]
    assert len(groups) == 1
    assert groups[0]['lr_mult'] == 5.0 and groups[0]['weight_decay'] == 0.0


def test_flops_drop_the_conv():
    with_conv, without = build(**dict(REV, mem_conv=True)), build(**REV)
    assert flops_per_token(with_conv) - flops_per_token(without) == 6 * TINY['n_embd'] * 4


def test_arm_b_budget_with_two_heads_at_double_width():
    """ The revision keeps arm B's table budget (459 008). With K = 2 at mem_dim 128 the
    concatenation is as wide as B's (4 heads x 2 orders x 64 = 2 x 2 x 128 = 512), so the
    projections cost the same and the module differs from B's only by the conv. """
    cfg = dict(n_layer=3, n_head=2, n_embd=128, block_size=64, vocab_size=8192,
               bias=False, dropout=0.0, memory=True, mem_params=459008, mem_layers=(1,))
    b = build(**dict(cfg, mem_heads=4, mem_dim=64))
    rv = build(**dict(cfg, mem_heads=2, mem_dim=128, mem_conv=False))
    tb, db = memory_params(b)
    tr, dr = memory_params(rv)
    assert db - dr == 128 * 4                               # the conv, nothing else
    assert abs(tb - tr) / tb < 0.001                        # prime rounding only


def test_the_phase_three_module_is_still_the_default():
    assert GPTConfig().mem_conv is True
    m = build(memory=True, mem_params=8192, mem_layers=(1,))
    assert hasattr(m.memory, 'conv') and m.memory.w_v.weight.abs().sum() > 0


def test_arm_d_without_conv_is_refused():
    with pytest.raises(AssertionError):
        build(**dict(REV, loop_iters=3, mem_reread=True))


def test_scale_grad_identity_forward_scaled_backward():
    """ phase 4b, arm M-std-al-w: the forward is bitwise the input; the gradient is multiplied by w """
    import torch
    from memory import _ScaleGrad
    x = torch.randn(2, 5, 3, requires_grad=True)
    w = torch.tensor([[1.0, 0.05, 0.0, 1.0, 0.5]] * 2)[..., None]
    y = _ScaleGrad.apply(x, w)
    assert torch.equal(y, x)
    y.sum().backward()
    assert torch.equal(x.grad, w.expand_as(x))
