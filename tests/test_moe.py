"""
MOE-38 (owner 28.10): model.MoE -- at E = 1 the block is the dense MLP bit for bit and the model is built from the same random draws; the
Switch load-balance loss is 1 at uniform routing and E when every token goes to one expert, and a step down its gradient spreads the load.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import GPT, GPTConfig, MoE                                   # noqa: E402


def cfg(**kw):
    return GPTConfig(**(dict(block_size=32, vocab_size=97, n_layer=2, n_head=2, n_embd=32, dropout=0.0, bias=False) | kw))


def test_single_expert_is_the_dense_model():
    torch.manual_seed(3)
    dense = GPT(cfg())
    torch.manual_seed(3)
    moe = GPT(cfg(moe_experts=1))
    sd, sm = dense.state_dict(), moe.state_dict()
    for k, v in sd.items():                                              # the same draws: expert 0 = the dense MLP, the rest identical
        km = k.replace('.mlp.', '.mlp.experts.0.')
        assert torch.equal(v, sm[km]), k
    x = torch.randint(0, 97, (3, 32))
    ld, lm = dense(x, x)[1], moe(x, x)[1]
    assert torch.equal(ld, lm)
    assert all(float(b.mlp.aux) == 1.0 for b in moe.transformer.h)        # the balance loss of one expert is a constant


def test_balance_loss_and_its_gradient():
    m = MoE(cfg(moe_experts=4))
    with torch.no_grad():
        m.router.zero_()
        m.router[:, 0] = 1.0                                              # every token to expert 0
    x = torch.ones(2, 16, 32)
    m(x)
    assert abs(float(m.aux) - 4.0) < 0.05 and m.stats[0][0] == 32         # collapsed: E · 1 · P_0 ≈ E
    with torch.no_grad():
        m.router.zero_()
    x = torch.randn(2, 16, 32)
    m(x)
    assert abs(float(m.aux) - 1.0) < 0.6                                  # near-uniform probabilities: ≈ 1
    torch.manual_seed(0)
    m = MoE(cfg(moe_experts=4))
    with torch.no_grad():
        m.router.normal_(0, 0.02)
        m.router[:, 0] += 0.3                                             # skewed toward expert 0
    x = torch.randn(4, 16, 32)
    m(x)
    a0, share0 = float(m.aux), float(m.stats[0][0]) / 64
    m.aux.backward()
    with torch.no_grad():
        m.router -= 5.0 * m.router.grad
    m(x)
    assert float(m.aux) < a0 and float(m.stats[0][0]) / 64 <= share0      # the load spreads
