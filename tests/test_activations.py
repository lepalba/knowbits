"""
The activation zoo of the DESIGN notes (not in this repository) section 4: every variant is a drop-in for GELU, starts
where GELU starts, stays finite far outside the fitted range, and costs what the width
compensation says it costs.

One criterion from DESIGN is *not* met and is pinned here rather than quietly relaxed:
`eml2` cannot be initialised within 0.05 of GELU.  See
`test_eml2_cannot_reach_the_design_threshold_and_that_is_recorded`.
"""

import os
import sys

import pytest
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import activations                                   # noqa: E402
from model import GPT, GPTConfig                     # noqa: E402

GRID = torch.linspace(-4.0, 4.0, 2001)
WIDE = torch.linspace(-50.0, 50.0, 4001)
PARAMETRIC = ('pau', 'spline', 'eml2', 'eml3', 'eml3c')
THRESHOLD = 0.05          # the DESIGN notes (not in this repository) section 4
EML2_BEST_KNOWN = 0.061   # best of ~100 restarts and three polish schedules


def build(kind, hidden=64):
    return activations.make(kind, hidden)


@pytest.mark.parametrize('kind', activations.KINDS)
def test_shape_is_preserved_and_output_is_finite_far_outside_the_fit(kind):
    act = build(kind)
    x = WIDE[None, :].expand(3, -1).clone()
    y = act(x[..., :64]) if kind in ('spline', 'eml3c') else act(x)
    assert y.shape == (x if kind not in ('spline', 'eml3c') else x[..., :64]).shape
    assert torch.isfinite(y).all(), f"{kind} is not finite on [-50, 50]"


@pytest.mark.parametrize('kind', PARAMETRIC)
def test_gradients_are_finite(kind):
    act = build(kind)
    x = torch.linspace(-10, 10, 64, requires_grad=True)
    act(x).sum().backward()
    assert torch.isfinite(x.grad).all()
    for name, p in act.named_parameters():
        assert p.grad is None or torch.isfinite(p.grad).all(), name


@pytest.mark.parametrize('kind', ('pau', 'eml3'))
def test_the_stored_fit_starts_within_the_design_threshold_of_gelu(kind):
    """ A branch must differ from the baseline in what it learns, not where it starts. """
    err = (build(kind)(GRID) - F.gelu(GRID)).abs().max().item()
    assert err < THRESHOLD, f"{kind}: L-inf {err:.4f}"


def test_eml3_per_channel_starts_identical_to_the_per_layer_one():
    per_channel, per_layer = build('eml3c', hidden=8), build('eml3')
    x = GRID[:, None].expand(-1, 8)
    assert torch.allclose(per_channel(x), per_layer(x), atol=1e-6)


def test_spline_starts_exactly_at_silu():
    """ Its weights are zero at init by design, so this is exact, not approximate. """
    act = build('spline', hidden=4)
    x = GRID[:, None].expand(-1, 4)
    assert torch.allclose(act(x), F.silu(x), atol=0)


def test_eml2_cannot_reach_the_design_threshold_and_that_is_recorded():
    """ the DESIGN notes (not in this repository) section 4 asks every variant to start within 0.05 of GELU. `eml2`
    does not: six parameters of `exp(ax+b) - ln(softplus(cx+d))` plus an affine tail get to
    about 0.06 and no further, over ~100 restarts and three polish schedules
    (activations/fit_init.py).  Pinned so it cannot drift in either direction unnoticed: a
    smaller number means someone found a better basin and the note should be revisited, a
    larger one means the stored fit has regressed.  The consequence for phase 2 is that the
    eml2 branch starts measurably off GELU, and any difference it shows carries that.
    """
    err = (build('eml2')(GRID) - F.gelu(GRID)).abs().max().item()
    assert THRESHOLD < err <= EML2_BEST_KNOWN + 0.005, f"eml2 L-inf {err:.4f}"


@pytest.mark.parametrize('kind', activations.KINDS)
def test_the_width_compensation_keeps_the_mlp_at_the_gelu_budget(kind):
    """ Equal parameters is the whole comparison; h' is what pays for the activation. """
    for d in (128, 512):
        for bias in (False, True):
            h = activations.mlp_hidden(d, kind, bias)
            cost = activations._mlp_params(d, h, bias) + activations.act_params(kind, h)
            target = activations._mlp_params(d, 4 * d, bias)
            assert cost <= target, f"{kind} d={d} bias={bias}: {cost} > {target}"
            # and it is the *largest* such width
            over = activations._mlp_params(d, h + 1, bias) + activations.act_params(kind, h + 1)
            assert over > target or h == 4 * d


@pytest.mark.parametrize('kind', activations.KINDS)
def test_a_whole_model_builds_and_stays_within_the_gelu_parameter_count(kind):
    torch.manual_seed(0)
    ref = GPT(GPTConfig(n_layer=2, n_head=2, n_embd=128, block_size=32, vocab_size=64,
                        bias=False, dropout=0.0, act='gelu'))
    torch.manual_seed(0)
    got = GPT(GPTConfig(n_layer=2, n_head=2, n_embd=128, block_size=32, vocab_size=64,
                        bias=False, dropout=0.0, act=kind))
    n_ref = sum(p.numel() for p in ref.transformer.h.parameters())
    n_got = sum(p.numel() for p in got.transformer.h.parameters())
    assert n_got <= n_ref
    assert n_got >= n_ref - 4 * 128, (kind, n_ref, n_got)   # rounding of h', not a gap
    with torch.no_grad():
        logits, _ = got(torch.randint(64, (2, 32)), None)
    assert torch.isfinite(logits).all()


def test_gelu_costs_one_elementwise_op_and_eml_costs_more():
    ops = {k: activations.elementwise_ops(k) for k in activations.KINDS}
    assert ops['gelu'] == 1
    assert ops['eml2'] < ops['eml3'] and ops['pau'] < ops['spline']
    assert all(v >= 1 for v in ops.values())


@pytest.mark.parametrize('kind', ('spline', 'eml3c'))
def test_activation_parameters_never_get_weight_decay(kind):
    """ They are the shape of a nonlinearity, not a weight matrix. Decaying them would pull
    every variant back toward a degenerate activation, and phase 2 would be comparing how
    fast each form gets flattened (model.py configure_optimizers, decided 14.09). """
    model = GPT(GPTConfig(n_layer=2, n_head=2, n_embd=64, block_size=16, vocab_size=64,
                          bias=False, dropout=0.0, act=kind))
    act_ids = {id(p) for b in model.transformer.h for p in b.mlp.gelu.parameters()}
    assert act_ids, kind
    for group in model.configure_optimizers(0.1, 1e-3, (0.9, 0.95), 'cpu').param_groups:
        if group['weight_decay'] != 0.0:
            assert not (act_ids & {id(p) for p in group['params']}), kind
