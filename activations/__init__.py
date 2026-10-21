"""
Trainable pointwise activations for phase 2 (the DESIGN notes (not in this repository) section 4, the PLAN notes (not in this repository) "Фаза 2").

Q2 asks whether the "thinking" part of a network is limited by the expressiveness of its
pointwise nonlinearity.  Every variant here is a drop-in replacement for `nn.GELU()` inside
`MLP`: same shape in, same shape out, so the only thing that changes between branches is the
nonlinearity and the width that pays for it.

**Equal parameters is the whole comparison, so the width pays for the activation.**  A
branch with a trainable activation gets a narrower MLP: `h'` is the largest hidden width for
which the MLP plus the activation still fits the parameter count of a GELU MLP at `4d`.  For
a per-layer activation that is a rounding correction (10 parameters against 8d²); for a
per-channel one it is real (`spline` at d=512 loses ~1.6% of its width).  `mlp_hidden()`
returns h' and the config prints it.

**Every variant starts as GELU.**  The coefficients in `init.json` are least-squares fits on
[-4, 4] produced by `fit_init.py` and checked in, so a run with `act='pau'` starts from a
function within 0.05 of GELU everywhere in that range (tests/test_activations.py asserts it)
and any difference in the result is training, not a different starting point.  `spline` is
the exception by design: its weights start at zero, so it starts exactly at SiLU.

**Cost is counted, not measured.**  `elementwise_ops()` reports elementwise operations per
element with `exp` and `log` counted as one each -- the convention the DESIGN notes (not in this repository) section 4
asks for, so that a branch whose activation is cheap in parameters but expensive in
transcendentals can be seen as such.  It is a count, not a wall-clock claim.
"""

from __future__ import annotations

import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

KINDS = ('gelu', 'pau', 'spline', 'eml2', 'eml3', 'eml3c')

PAU_NUM, PAU_DEN = 5, 4     # Padé degrees, the DESIGN notes (not in this repository) section 4
SPLINE_G = 8                # gaussian bumps per channel
SPLINE_LO, SPLINE_HI = -3.0, 3.0
SPLINE_SIGMA = 0.75
EML_EPS = 1e-3
EML_CLAMP = 10.0            # exp is clamped, not the input: eml(a, b) = exp(min(a, 10)) - ln b

INIT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'init.json')


def load_init():
    with open(INIT_PATH) as f:
        return json.load(f)


class PAU(nn.Module):
    """ Padé (5, 4) in the safe form: the denominator is 1 plus absolute values, so it can
    never cross zero and the activation has no poles anywhere on the real line. """

    def __init__(self, init=None):
        super().__init__()
        init = init or load_init()['pau']
        self.num = nn.Parameter(torch.tensor(init['num'], dtype=torch.float32))
        self.den = nn.Parameter(torch.tensor(init['den'], dtype=torch.float32))

    def forward(self, x):
        p = self.num[0].expand_as(x).clone()
        q = torch.ones_like(x)
        xp = x
        for i in range(1, PAU_NUM + 1):
            p = p + self.num[i] * xp
            if i <= PAU_DEN:
                q = q + (self.den[i - 1] * xp).abs()
            if i < PAU_NUM:
                xp = xp * x
        return p / q


class Spline(nn.Module):
    """ KAN-lite: a learnable bump on every channel, on top of a fixed SiLU.

    This is the honest per-neuron analogue of a KAN at equal parameters -- the linear layers
    stay linear, only the nonlinearity becomes learnable.  Weights start at zero, so the
    module starts exactly at SiLU and the bumps are what training adds.
    """

    def __init__(self, hidden, g=SPLINE_G):
        super().__init__()
        mu = torch.linspace(SPLINE_LO, SPLINE_HI, g)
        self.register_buffer('mu', mu)
        self.sigma = SPLINE_SIGMA
        self.w = nn.Parameter(torch.zeros(hidden, g))

    def forward(self, x):
        z = (x.unsqueeze(-1) - self.mu) / self.sigma
        bumps = torch.exp(-z * z)
        return F.silu(x) + (bumps * self.w).sum(-1)


def _eml(a, b):
    return torch.exp(a.clamp(max=EML_CLAMP)) - torch.log(b)


def _sp(x):
    return F.softplus(x) + EML_EPS


class EML(nn.Module):
    """ The eml tree: `eml(a, b) = exp(a) - ln(b)`, composed to depth 2 or 3, with an affine
    normalisation on the output so the fit to GELU has somewhere to put the scale.

    depth 2:  eml(u1, sp(u2))                                      6 parameters
    depth 3:  eml(eml(u1, sp(u2)), sp(eml(u3, sp(u4))))           10 parameters

    `per_channel` gives every hidden unit its own copy of those parameters; it is the
    variant the DESIGN notes (not in this repository) only wants tried if the per-layer one is not worse than GELU.
    """

    def __init__(self, depth=2, hidden=None, init=None, per_channel=False):
        super().__init__()
        assert depth in (2, 3)
        self.depth, self.per_channel = depth, per_channel
        init = init or load_init()[f'eml{depth}']
        n_u = 2 if depth == 2 else 4
        shape = (n_u, hidden) if per_channel else (n_u,)
        assert not per_channel or hidden, 'per-channel eml needs the hidden width'

        def spread(vals):
            t = torch.tensor(vals, dtype=torch.float32)
            return t[:, None].expand(n_u, hidden).contiguous() if per_channel else t

        self.a = nn.Parameter(spread(init['a']))
        self.b = nn.Parameter(spread(init['b']))
        c = torch.tensor(init['c'], dtype=torch.float32)
        d = torch.tensor(init['d'], dtype=torch.float32)
        if per_channel:
            c, d = c.expand(hidden).contiguous(), d.expand(hidden).contiguous()
        self.c, self.d = nn.Parameter(c), nn.Parameter(d)

    def _u(self, i, x):
        return self.a[i] * x + self.b[i]

    def forward(self, x):
        if self.depth == 2:
            f = _eml(self._u(0, x), _sp(self._u(1, x)))
        else:
            inner = _eml(self._u(2, x), _sp(self._u(3, x)))
            f = _eml(_eml(self._u(0, x), _sp(self._u(1, x))), _sp(inner))
        return self.c * f + self.d


def make(kind, hidden):
    """ The module that replaces nn.GELU() in an MLP of width `hidden`. """
    if kind == 'gelu':
        return nn.GELU()
    if kind == 'pau':
        return PAU()
    if kind == 'spline':
        return Spline(hidden)
    if kind == 'eml2':
        return EML(depth=2)
    if kind == 'eml3':
        return EML(depth=3)
    if kind == 'eml3c':
        return EML(depth=3, hidden=hidden, per_channel=True)
    raise ValueError(f"unknown activation {kind!r}; known: {', '.join(KINDS)}")


def act_params(kind, hidden):
    """ Parameters the activation itself costs, which the MLP width has to give back. """
    return {'gelu': 0,
            'pau': PAU_NUM + 1 + PAU_DEN,
            'spline': hidden * SPLINE_G,
            'eml2': 6,
            'eml3': 10,
            'eml3c': 10 * hidden}[kind]


def _mlp_params(n_embd, hidden, bias):
    return 2 * n_embd * hidden + ((hidden + n_embd) if bias else 0)


def mlp_hidden(n_embd, kind, bias=False):
    """ The widest MLP whose parameters, activation included, still fit a GELU MLP at 4d.

    the DESIGN notes (not in this repository) writes the condition as `2*d*h' + params_act(h') = 8d^2`; this solves the
    same equation exactly, biases included, and rounds down rather than pretending h' is
    an integer solution.
    """
    target = _mlp_params(n_embd, 4 * n_embd, bias)
    if kind == 'gelu':
        return 4 * n_embd
    h = 4 * n_embd
    while h > 1 and _mlp_params(n_embd, h, bias) + act_params(kind, h) > target:
        h -= 1
    return h


def elementwise_ops(kind):
    """ Elementwise operations per element, exp and log counted as one each.

    A count under the stated convention, not a measurement: the numbers say where eml is
    expensive in transcendentals relative to how cheap it is in parameters, which is exactly
    what a bits-per-FLOP comparison would otherwise hide.
    """
    return {'gelu': 1,                       # the tanh/erf form, counted as one
            'pau': 2 * PAU_NUM + 3 * PAU_DEN + 1,
            'spline': 6 * SPLINE_G + 2,
            'eml2': 12,
            'eml3': 25,
            'eml3c': 25}[kind]


def describe(kind, n_embd, bias=False):
    h = mlp_hidden(n_embd, kind, bias)
    return (f"act={kind}: h'={h} (4d={4 * n_embd}), "
            f"параметров активации {act_params(kind, h):,}, "
            f"MLP {_mlp_params(n_embd, h, bias) + act_params(kind, h):,} "
            f"против {_mlp_params(n_embd, 4 * n_embd, bias):,} у GELU, "
            f"поэлементных операций {elementwise_ops(kind)}")
