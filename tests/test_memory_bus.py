"""
memory_bus.py (the PHASE4 notes (not in this repository) 1.4): the blockwise 8-bit Adam against the same sparse (per-row step count) Adam in fp32 on a toy
problem -- a recorded bound on the divergence, set BEFORE the first run (the project log, 11.10): the final loss of 8-bit <= 1.10 x the fp32
loss + 1e-3, and ||p8 - p32|| / ||p32 - p0|| <= 0.10. The row store on the host is deterministic.
"""

import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from memory_bus import Adam8bit, RowStore                               # noqa: E402

BOUND_LOSS, BOUND_PARAM = 1.10, 0.10


def sparse_adam_fp32(p, rows, grad, state, lr, b1=0.9, b2=0.999, eps=1e-8):
    m, v, t = state
    m[rows] = b1 * m[rows] + (1 - b1) * grad
    v[rows] = b2 * v[rows] + (1 - b2) * grad * grad
    t[rows] += 1
    tf = t[rows].float()[:, None]
    p[rows] -= lr * (m[rows] / (1 - b1 ** tf)) / ((v[rows] / (1 - b2 ** tf)).sqrt() + eps)


def test_adam8bit_vs_fp32_toy():
    g = torch.Generator().manual_seed(0)
    N, d, steps, lr = 64, 300, 400, 1e-2
    target = torch.randn(N, d, generator=g)
    p0 = torch.randn(N, d, generator=g) * 0.02
    p32 = p0.clone()
    st = (torch.zeros(N, d), torch.zeros(N, d), torch.zeros(N, dtype=torch.int32))
    p8 = p0.to(torch.bfloat16)
    opt = Adam8bit(N, d, lr=lr)
    for _ in range(steps):
        rows = torch.randperm(N, generator=g)[:16]
        sparse_adam_fp32(p32, rows, 2 * (p32[rows] - target[rows]) / d, st, lr)
        opt.step(p8, rows, 2 * (p8[rows].float() - target[rows]) / d)
    l32 = float(((p32 - target) ** 2).mean())
    l8 = float(((p8.float() - target) ** 2).mean())
    div = float((p8.float() - p32).norm() / (p32 - p0).norm())
    print(f'loss fp32 {l32:.5f}, 8-bit {l8:.5f}; param divergence {div:.4f}')
    assert l8 <= BOUND_LOSS * l32 + 1e-3
    assert div <= BOUND_PARAM


def test_state_bytes_and_store():
    opt = Adam8bit(4, 1856)
    assert opt.bytes_per_row() < 3800                      # ≈ 3.7 KB of states per row at d = 1856 (section 1.4)
    a, b = RowStore(100, 64), RowStore(100, 64)
    rows = torch.tensor([3, 7, 50])
    for s in (a, b):
        s.step(rows, torch.ones(3, 64))
    assert torch.equal(a.gather(rows), b.gather(rows))
    assert not torch.equal(a.gather(rows), RowStore(100, 64).gather(rows))
