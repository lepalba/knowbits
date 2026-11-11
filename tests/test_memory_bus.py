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


def test_adam_lr_per_row():
    """ phase 5b, arm M-lr-df (owner 08.11): Adam8bit.lr_rows -- the first step of a row moves its elements by its own lr (|Δ| = lr at t = 1);
    None keeps the scalar lr byte for byte """
    import torch
    from memory_bus import RowStore
    a, b = RowStore(6, 32, seed=3), RowStore(6, 32, seed=3)
    b.opt.lr_rows = torch.tensor([3e-2, 1e-2, 3e-2, 1e-2, 1e-2, 1e-2])
    rows, g = torch.tensor([0, 1]), torch.randn(2, 32)
    r0 = a.rows[rows].float().clone()
    a.step(rows, g)
    b.step(rows, g)
    da, db = ((s.rows[rows].float() - r0).abs() for s in (a, b))
    assert torch.allclose(da.mean(1), torch.tensor([1e-2, 1e-2]), rtol=0.05)
    assert torch.allclose(db.mean(1), torch.tensor([3e-2, 1e-2]), rtol=0.05)
    c = RowStore(6, 32, seed=3)
    c.opt.lr_rows = None
    c.step(rows, g)
    assert torch.equal(c.rows, a.rows)


def test_adam_lr_sqrt():
    """ phase 5b, the √t schedule (owner 10.11), the 8-bit Adam of the rows: the step of a row's t-th update is max(1e-2, a/√t) (a constant
    gradient: m̂ / √v̂ = 1), each row by its own counter; a = 0.01 -- byte for byte as without the schedule """
    import math
    import torch
    from memory_bus import Adam8bit
    a, d = 0.05, 256
    opt = Adam8bit(2, d, lr=1e-2)
    opt.lr_sqrt_a = a
    p = torch.zeros(2, d)
    seen = {0: 0, 1: 0}
    for k in range(40):
        rows = torch.tensor([0, 1]) if k >= 7 else torch.tensor([0])
        g = torch.ones(len(rows), d)
        new = opt.update(p[rows].clone(), rows, g)
        dlt = (new - p[rows]).abs().mean(1)
        p[rows] = new
        for i, r in enumerate(rows.tolist()):
            seen[r] += 1
            want = max(1e-2, a / math.sqrt(seen[r]))
            assert abs(float(dlt[i]) - want) < 1e-6 * max(1.0, want / 1e-2), (r, seen[r], float(dlt[i]), want)
    assert (int(opt.t[0]), int(opt.t[1])) == (40, 33)
    x, y = Adam8bit(5, 64, lr=1e-2), Adam8bit(5, 64, lr=1e-2)
    y.lr_sqrt_a = 0.01
    gen = torch.Generator().manual_seed(4)
    px, py = torch.randn(5, 64, generator=gen), None
    py = px.clone()
    for k in range(10):
        rows = torch.tensor([k % 5, (k + 1) % 5])
        g = torch.randn(2, 64, generator=gen)
        px[rows], py[rows] = x.update(px[rows], rows, g), y.update(py[rows], rows, g)
    assert torch.equal(px, py) and all(torch.equal(getattr(x, n), getattr(y, n)) for n in ('m_q', 'v_q', 'm_s', 'v_s', 't'))


def test_row_lr_sqrt_param_table():
    """ phase 5b, the √t schedule for a table as a parameter of a dense AdamW (the floor stand): the counter grows only at steps with a nonzero
    gradient of the row; the move of the row's t-th update is max(1e-2, a/√t); a row never read does not move; a = 0.01 -- byte for byte
    plain AdamW """
    import math
    import torch
    from memory_bus import RowLrSqrt

    def run(a, steps=30, seed=0, rand=False):
        torch.manual_seed(seed)
        w = torch.nn.Parameter(torch.randn(4, 8) * 0.02)
        opt = torch.optim.AdamW([w], lr=1e-2, betas=(0.9, 0.95), weight_decay=0.0, eps=1e-12)
        sch = RowLrSqrt(4, a, 1e-2) if a else None
        moves = []
        gen = torch.Generator().manual_seed(seed + 1)
        for k in range(steps):
            g = torch.randn(4, 8, generator=gen) if rand else torch.zeros(4, 8)
            if not rand:
                g[0] = 1.0                                  # every step
                if k % 2 == 0:
                    g[1] = 1.0                              # every other step (its moment keeps moving it on the others)
            w.grad = g.clone()
            before = w.detach().clone()
            if sch:
                sch.before(w)
            opt.step()
            if sch:
                sch.after(w)
            moves.append((w.detach() - before).abs().mean(1))
        return w.detach(), sch, moves

    a = 0.05
    w, sch, moves = run(a)
    assert sch.t.tolist() == [30, 15, 0, 0]
    for k, m in enumerate(moves):                           # row 0: constant gradient every step -- m̂ / √v̂ = 1
        want = max(1e-2, a / math.sqrt(k + 1))
        assert abs(float(m[0]) - want) < 1e-5 * (want / 1e-2), (k, float(m[0]), want)
        assert float(m[2]) == 0.0 and float(m[3]) == 0.0
    base, _, _ = run(0.0, rand=True, seed=3)
    same, _, _ = run(0.01, rand=True, seed=3)
    assert torch.equal(base, same)


def test_split_table_adagrad():
    """ phase 5b, the rows on a sparse AdaGrad (owner 10.11): the table group leaves the backbone's AdamW for its own AdaGrad; with a constant
    |g| the k-th update of a row moves it by η/√k; rows (elements) with a zero gradient do not move and do not accumulate; 4 · d bytes of state
    per row """
    import math
    import torch
    from memory_bus import split_table_adagrad
    torch.manual_seed(0)
    w, t = torch.nn.Parameter(torch.randn(3, 3)), torch.nn.Parameter(torch.randn(5, 4) * 0.02)
    opt = torch.optim.AdamW([{'params': [w], 'table': False}, {'params': [t], 'table': True, 'weight_decay': 0.0}], lr=1e-3)
    ada = split_table_adagrad(opt, 0.08)
    assert len(opt.param_groups) == 1 and opt.param_groups[0]['params'][0] is w and ada.param_groups[0]['params'][0] is t
    for k in range(1, 21):
        g = torch.zeros(5, 4)
        g[0] = 1.0                                          # every step
        if k % 3 == 0:
            g[1, :2] = -2.0                                 # two elements, every third step
        t.grad = g
        before = t.detach().clone()
        ada.step()
        mv = (t.detach() - before).abs()
        assert torch.allclose(mv[0], torch.full((4,), 0.08 / math.sqrt(k)), rtol=1e-5)
        assert float(mv[2:].abs().max()) == 0.0 and (k % 3 == 0 or float(mv[1].max()) == 0.0) and float(mv[1, 2:].max()) == 0.0
    acc = ada.state[t]['sum']
    assert acc.shape == (5, 4) and acc.element_size() * acc.shape[1] == 16 and int((acc > 0).any(1).sum()) == 2


def test_adagrad_rows():
    """ phase 5b, M-adagrad-960 (owner 10.11; the conditions of the launch): AdaGradRows behind the bus -- with a constant |g| the k-th update
    of a row moves it by η/√k (fp32 exactly, fp16 / 8bit within the format; 8bit exactly at a uniform |g| in a block); a row not read, or read
    with an all-zero gradient, keeps its values and its state byte for byte; an element with g = 0 in a live row does not move (and in fp16 /
    fp32 does not accumulate); the state per row at d = 960 -- 980 / 1 924 / 3 844 B; without row_opt the store is the 8-bit Adam as before """
    import math
    from memory_bus import AdaGradRows
    for acc, tol in (('fp32', 1e-6), ('fp16', 2e-3), ('8bit', 1e-6)):
        st = RowStore(4, 300, device='cpu', init_std=0.02, seed=3, row_opt={'lr': 0.08, 'eps': 1e-10, 'acc': acc})
        for k in range(1, 31):
            g = torch.zeros(3, 300)
            g[0] = 0.5                                      # row 0: every step, a constant |g| on every element
            g[1, :10] = -2.0                                # row 1: read, only its first 10 elements have a gradient
            before = st.rows.float().clone()
            o = {n: getattr(st.opt, n).clone() for n in ('s_q', 's_s', 'a', 't', 'last') if hasattr(st.opt, n)}
            st.step(torch.tensor([0, 1, 2]), g)             # row 2: read with an all-zero gradient; row 3: not read
            new = (st.opt.state(torch.tensor([0]))[0])      # the stored acc: k · 0.25 per element
            # the bf16 rows round the move; compare against the fp32 update of the same values
            ref = (before[0] - 0.08 * 0.5 / (new.sqrt() + 1e-10)).to(torch.bfloat16).float() if acc != '8bit' else None
            assert torch.allclose(new, torch.full((300,), 0.25 * k), rtol=tol), (acc, k)
            if ref is not None:
                assert torch.equal(st.rows[0].float(), ref), (acc, k)
            assert torch.equal(st.rows[2], before[2].to(torch.bfloat16)) and torch.equal(st.rows[3], before[3].to(torch.bfloat16))
            assert torch.equal(st.rows[1, 10:], before[1, 10:].to(torch.bfloat16))
            for n, v in o.items():                          # rows 2 and 3: the state untouched
                assert torch.equal(getattr(st.opt, n)[2:], v[2:]), (acc, n)
            if acc != '8bit':
                assert float(st.opt.a[1, 10:].abs().max()) == 0.0
        assert st.opt.t.tolist() == [30, 30, 0, 0]
    assert [AdaGradRows(1, 960, acc=a).bytes_per_row() for a in ('8bit', 'fp16', 'fp32')] == [980, 1924, 3844]
    for acc in ('fp32', 'fp16', '8bit'):                   # the k-th move on fp32 values: η/√k (constant |g| = 0.5 on every element)
        ag = AdaGradRows(1, 960, acc=acc)
        for k in range(1, 41):
            p = ag.update(torch.zeros(1, 960), torch.tensor([0]), torch.full((1, 960), 0.5))
            assert torch.allclose(p, torch.full((1, 960), -0.08 / math.sqrt(k)), rtol=1e-6), (acc, k)
    s0, s1 = RowStore(4, 8, seed=9), RowStore(4, 8, seed=9, row_opt=None)
    for _ in range(3):
        g = torch.randn(2, 8)
        s0.step(torch.tensor([0, 2]), g)
        s1.step(torch.tensor([0, 2]), g)
    assert type(s1.opt).__name__ == 'Adam8bit' and torch.equal(s0.rows, s1.rows) and torch.equal(s0.opt.m_q, s1.opt.m_q)


def test_rows_move_without_gradient():
    """ phase 5b (owner 10.11), the comparability of the stands: (b) behind the bus (8-bit Adam of RowStore, one step over the rows read in the
    optimizer step) a row not read does not move and keeps its counter; a row read with a zero gradient takes a step (its counter grows) and
    moves by its accumulated m; for comparison, the floor stand (a table parameter in a dense AdamW, wd 0 -- model.configure_optimizers) moves
    a row with a zero gradient by its m at every step """
    torch.manual_seed(0)
    st = RowStore(4, 8, device='cpu', init_std=0.02, lr=1e-2, seed=5)
    for _ in range(3):                                      # rows 0 and 1 read with a gradient
        st.step(torch.tensor([0, 1]), torch.ones(2, 8))
    r0, r1, t1 = st.rows[0].clone(), st.rows[1].clone(), int(st.opt.t[1])
    for k in range(3):                                      # row 0 read with a zero gradient, row 1 not read
        st.step(torch.tensor([0]), torch.zeros(1, 8))
    assert torch.equal(st.rows[1], r1) and int(st.opt.t[1]) == t1 == 3
    assert int(st.opt.t[0]) == 6 and float((st.rows[0].float() - r0.float()).abs().max()) > 0
    tbl = torch.nn.Parameter(torch.zeros(3, 4))
    opt = torch.optim.AdamW([{'params': [tbl], 'weight_decay': 0.0}], lr=1e-2)
    tbl.grad = torch.zeros(3, 4)
    tbl.grad[0] = 1.0
    opt.step()
    before = tbl.detach().clone()
    tbl.grad = torch.zeros(3, 4)                            # dense: a zero gradient, still a step for every row
    opt.step()
    assert float((tbl.detach()[0] - before[0]).abs().min()) > 0 and torch.equal(tbl.detach()[1:], before[1:])
