"""
Phase 4a, the PHASE4 notes (not in this repository) section 1.4 (owner's decisions, the project log, 11.10 10:05): the memory layer BEHIND THE BUS.

The table lives on the host: rows bf16 (d values) + 8-bit Adam states (m and v, d bytes each, a float scale per block of 256) --
≈ 7.4 KB per row at d = 1856. A training step reads only the rows of its micro-batch: the candidates are known in the loader
before the forward -> unique row ids -> gather on the host into a pinned buffer -> a copy to the card on a side CUDA stream during
step k for micro-batch k+1 -> forward / backward on the card over the gathered rows (a leaf tensor) -> the gradients of the unique
rows back to the host -> a sparse Adam step on the host in a background thread. No swap.

`Adam8bit` -- our blockwise 8-bit Adam (owner: our own, blocks of 256 as bitsandbytes), device-agnostic torch: the SAME code runs on
the host table and on a card table, which is what the identity test (a) compares. Quantization per block of 256 values of a row:
m -- signed, linear, int8 in [-127, 127] times absmax/127; v -- stored as sqrt(v), unsigned, linear, uint8 in [0, 255] times
absmax/255 (the square root halves the dynamic range). Bias correction per ROW (a row's own step count: sparse, lazy Adam);
weight decay 0 (section 1.3).

`RowStore` -- rows + states on one device (host or card): gather(rows) -> (U, d) bf16; step(rows, grad).
`Bus` -- the overlapped pipeline: prefetch(k, rows) in a background thread + side stream; take(k) -> a leaf on the card; give(k,
grad) -> async copy back + store.step in a background thread.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import torch

BLOCK = 256


class Adam8bit:
    def __init__(self, n_rows, d, device='cpu', lr=1e-2, betas=(0.9, 0.999), eps=1e-8, block=BLOCK):
        self.d, self.block, self.lr, self.b1, self.b2, self.eps = d, block, lr, betas[0], betas[1], eps
        self.nb = (d + block - 1) // block
        self.pad = self.nb * block - d
        self.m_q = torch.zeros(n_rows, d, dtype=torch.int8, device=device)          # unpadded: d bytes per state
        self.v_q = torch.zeros(n_rows, d, dtype=torch.uint8, device=device)
        self.m_s = torch.zeros(n_rows, self.nb, dtype=torch.float32, device=device)
        self.v_s = torch.zeros(n_rows, self.nb, dtype=torch.float32, device=device)
        self.t = torch.zeros(n_rows, dtype=torch.int32, device=device)

    def bytes_per_row(self):
        return self.d * 2 + self.nb * 8 + 4

    def _blocks(self, x):
        if self.pad:
            x = torch.nn.functional.pad(x, (0, self.pad))
        return x.view(x.shape[0], self.nb, self.block)

    def state(self, rows):
        """ dequantized (m, v) of the rows, (U, d) fp32 """
        m = self._blocks(self.m_q[rows].float()) * (self.m_s[rows] / 127.0)[..., None]
        sv = self._blocks(self.v_q[rows].float()) * (self.v_s[rows] / 255.0)[..., None]
        return m.reshape(len(rows), -1)[:, :self.d], (sv * sv).reshape(len(rows), -1)[:, :self.d]

    def step(self, param, rows, grad):
        """ param (N, d) bf16 (updated in place at `rows`); rows (U,) long, unique; grad (U, d) """
        if len(rows) == 0:                     # a step without any key (short smoke batches): nothing to update
            return
        g = grad.float()
        m, v = self.state(rows)
        m = self.b1 * m + (1 - self.b1) * g
        v = self.b2 * v + (1 - self.b2) * g * g
        t = self.t[rows] + 1
        self.t[rows] = t
        tf = t.float()[:, None]
        mh = m / (1 - self.b1 ** tf)
        vh = v / (1 - self.b2 ** tf)
        p = param[rows].float() - self.lr * mh / (vh.sqrt() + self.eps)
        param[rows] = p.to(param.dtype)
        mb = self._blocks(m)
        ms = mb.abs().amax(-1).clamp_min(1e-30)
        self.m_q[rows] = torch.round(mb / ms[..., None] * 127.0).clamp(-127, 127).to(torch.int8).view(len(rows), -1)[:, :self.d]
        self.m_s[rows] = ms
        sb = self._blocks(v.sqrt())
        ss = sb.amax(-1).clamp_min(1e-30)
        self.v_q[rows] = torch.round(sb / ss[..., None] * 255.0).clamp(0, 255).to(torch.uint8).view(len(rows), -1)[:, :self.d]
        self.v_s[rows] = ss


class RowStore:
    """ the table rows (bf16) and their 8-bit Adam on one device """

    def __init__(self, n_rows, d, device='cpu', init_std=0.02, lr=1e-2, seed=1234, betas=(0.9, 0.999)):
        g = torch.Generator().manual_seed(seed)
        rows = torch.empty(n_rows, d, dtype=torch.bfloat16)
        for a in range(0, n_rows, 1 << 16):            # in chunks: 6M x 1856 in fp32 at once would be 44 GB
            b = min(n_rows, a + (1 << 16))
            rows[a:b] = (torch.randn(b - a, d, generator=g) * init_std).to(torch.bfloat16)
        self.rows = rows.to(device)
        self.opt = Adam8bit(n_rows, d, device=device, lr=lr, betas=betas)
        self.device = torch.device(device)
        self.lock = threading.Lock()

    def gather(self, rows, out=None):
        with self.lock:
            return torch.index_select(self.rows, 0, rows, out=out) if out is not None else self.rows[rows]

    def step(self, rows, grad):
        with self.lock:
            self.opt.step(self.rows, rows.to(self.device), grad.to(self.device))


class Bus:
    """ the overlapped pipeline between a host RowStore and the card (double buffers, a side stream, background threads) """

    def __init__(self, store, max_rows, device):
        self.store, self.dev = store, torch.device(device)
        d = store.rows.shape[1]
        self.host = [torch.empty(max_rows, d, dtype=torch.bfloat16).pin_memory() for _ in range(2)]
        self.host_g = [torch.empty(max_rows, d, dtype=torch.bfloat16).pin_memory() for _ in range(2)]
        self.card = [torch.empty(max_rows, d, dtype=torch.bfloat16, device=self.dev) for _ in range(2)]
        self.rows = [None, None]
        self.ready = [torch.cuda.Event() for _ in range(2)]
        self.freed = [torch.cuda.Event() for _ in range(2)]
        self.side = torch.cuda.Stream(self.dev)
        self.pool = ThreadPoolExecutor(max_workers=3)
        self.f_get = [None, None]
        self.f_put = [None, None]
        self.bytes_h2d = 0
        self.bytes_d2h = 0

    def _get(self, slot, rows):
        n = len(rows)
        self.store.gather(rows, out=self.host[slot][:n])
        with torch.cuda.stream(self.side):
            self.side.wait_event(self.freed[slot])
            self.card[slot][:n].copy_(self.host[slot][:n], non_blocking=True)
            self.ready[slot].record(self.side)

    def prefetch(self, k, rows):
        """ rows: (U,) long on the host, unique -- the rows of micro-batch k """
        slot = k % 2
        if self.f_put[slot] is not None:              # the host gradient buffer of this slot is reused below
            self.f_put[slot].result()
        if self.f_get[slot] is not None:
            self.f_get[slot].result()
        self.rows[slot] = rows
        self.bytes_h2d += len(rows) * self.host[slot].shape[1] * 2
        self.f_get[slot] = self.pool.submit(self._get, slot, rows)

    def wait_get(self, k):
        """ the host gather of micro-batch k is done (the table may change after this) """
        self.f_get[k % 2].result()

    def take(self, k):
        slot = k % 2
        self.f_get[slot].result()
        torch.cuda.current_stream().wait_event(self.ready[slot])
        n = len(self.rows[slot])
        return self.card[slot][:n].detach().requires_grad_(True)

    def _put(self, slot, rows, done, accumulate):
        done.synchronize()
        n = len(rows)
        if accumulate is None:
            self.store.step(rows, self.host_g[slot][:n])
        else:                                          # summed over the micro-batches of a step, applied by end_step
            accumulate.add(rows, self.host_g[slot][:n].clone())

    def end_step(self, accumulate):
        """ after the last give of an optimizer step: one 8-bit Adam step over the step's rows, in the background -> a future """
        pending = [f for f in self.f_put if f is not None]

        def run():
            for f in pending:
                f.result()
            rows, grad = accumulate.total()
            self.store.step(rows, grad)
        return self.pool.submit(run)

    def give(self, k, grad, accumulate=None):
        """ grad: (U, d) on the card, the gradient of take(k) """
        slot = k % 2
        rows = self.rows[slot]
        n = len(rows)
        main = torch.cuda.Event()
        main.record(torch.cuda.current_stream())
        done = torch.cuda.Event()
        with torch.cuda.stream(self.side):
            self.side.wait_event(main)
            self.host_g[slot][:n].copy_(grad.to(torch.bfloat16), non_blocking=True)
            done.record(self.side)
        grad.record_stream(self.side)
        self.freed[slot].record(torch.cuda.current_stream())
        self.bytes_d2h += n * self.host_g[slot].shape[1] * 2
        self.f_put[slot] = self.pool.submit(self._put, slot, rows, done, accumulate)

    def drain(self):
        for f in self.f_put + self.f_get:
            if f is not None:
                f.result()
        torch.cuda.synchronize()


class _Done:
    def result(self):
        return None


class CardBus:
    """ the reference of the identity test (a): the same interface and the same order of gathers and updates as Bus, with the
    store on the card and everything synchronous -- so the test compares only the transport """

    def __init__(self, store):
        self.store = store
        self.buf = [None, None]
        self.rows = [None, None]
        self.bytes_h2d = self.bytes_d2h = 0

    def prefetch(self, k, rows):
        slot = k % 2
        self.rows[slot] = rows
        self.buf[slot] = self.store.gather(rows.to(self.store.device)).clone()

    def wait_get(self, k):
        return None

    def take(self, k):
        return self.buf[k % 2].detach().requires_grad_(True)

    def give(self, k, grad, accumulate=None):
        rows = self.rows[k % 2]
        g = grad.to(torch.bfloat16)                    # the same rounding as the bus transfer
        if accumulate is None:
            self.store.step(rows, g)
        else:
            accumulate.add(rows.to(g.device), g.clone())

    def end_step(self, accumulate):
        rows, grad = accumulate.total()
        self.store.step(rows, grad)
        return _Done()

    def drain(self):
        return None
