"""
Phase 4a, docs/PHASE4.md section 1.4 (owner's decisions, STATUS 11.10 10:05): the memory layer BEHIND THE BUS.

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
import time
from concurrent.futures import ThreadPoolExecutor

import torch

BLOCK = 256


class Adam8bit:
    def __init__(self, n_rows, d, device='cpu', lr=1e-2, betas=(0.9, 0.999), eps=1e-8, block=BLOCK):
        self.d, self.block, self.lr, self.b1, self.b2, self.eps = d, block, lr, betas[0], betas[1], eps
        self.lr_rows = None            # phase 5b, arm M-lr-df (owner 08.11): a per-row lr (n_rows,) fp32; None -- the scalar lr (as before)
        self.lr_count_max = 0          # phase 5b, arm M-lr-count-960 (owner 09.11): > 0 -- an update whose number t (the row's own counter, this
        self.lr_count = 3e-2           #   update included) is <= lr_count_max goes with lr_count, the later ones with the lr above; 0 -- off
        self.lr_sqrt_a = 0.0           # phase 5b, the √t schedule (owner 10.11): > 0 -- the lr of a row's update t is max(lr, a / √t); 0 -- off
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
        param[rows] = self.update(param[rows].float(), rows, grad).to(param.dtype)

    def update(self, p, rows, grad):
        """ phase 5a-0 (owner 07.11): the step on the rows' values given in fp32, p (U, d) -> the new values (U, d) fp32; the states of
        `rows` are updated in place (the same arithmetic as step, which calls it) """
        g = grad.float()
        m, v = self.state(rows)
        m = self.b1 * m + (1 - self.b1) * g
        v = self.b2 * v + (1 - self.b2) * g * g
        t = self.t[rows] + 1
        self.t[rows] = t
        tf = t.float()[:, None]
        mh = m / (1 - self.b1 ** tf)
        vh = v / (1 - self.b2 ** tf)
        lr = self.lr if self.lr_rows is None else self.lr_rows[rows].to(p.dtype)[:, None]   # phase 5b (owner 08.11): lr per row
        if self.lr_count_max:          # phase 5b, arm M-lr-count-960 (owner 09.11): updates 1 .. lr_count_max of a row at lr_count
            base = lr if torch.is_tensor(lr) else torch.full((len(rows), 1), float(lr), dtype=p.dtype, device=p.device)
            lr = torch.where((t <= self.lr_count_max)[:, None], torch.tensor(float(self.lr_count), dtype=p.dtype, device=p.device), base)
        if self.lr_sqrt_a:             # phase 5b, the √t schedule (owner 10.11): only the rows whose a / √t is above the lr change (in float64)
            lt = self.lr_sqrt_a / t.double().sqrt()
            base = lr.double().squeeze(1) if torch.is_tensor(lr) else torch.full_like(lt, float(lr))
            hi = lt > base
            if bool(hi.any()):
                lr = torch.where(hi, lt, base).to(p.dtype)[:, None]
        p = p - lr * mh / (vh.sqrt() + self.eps)
        mb = self._blocks(m)
        ms = mb.abs().amax(-1).clamp_min(1e-30)
        self.m_q[rows] = torch.round(mb / ms[..., None] * 127.0).clamp(-127, 127).to(torch.int8).view(len(rows), -1)[:, :self.d]
        self.m_s[rows] = ms
        sb = self._blocks(v.sqrt())
        ss = sb.amax(-1).clamp_min(1e-30)
        self.v_q[rows] = torch.round(sb / ss[..., None] * 255.0).clamp(0, 255).to(torch.uint8).view(len(rows), -1)[:, :self.d]
        self.v_s[rows] = ss
        return p


ACC = ('8bit', 'fp16', 'fp32')


class AdaGradRows:
    """ phase 5b, arm M-adagrad-960 (owner 10.11): the rows behind the bus on a sparse AdaGrad -- per element acc += g², p ← p − lr · g /
    (√acc + eps), the accumulator from 0, no decay; the same interface as Adam8bit (step / update / bytes_per_row / t). A row with an all-zero
    gradient keeps its values and its state byte for byte; an element with g = 0 does not move (and, in fp16 / fp32, does not accumulate).
    The accumulator on the host (`acc`): '8bit' -- √acc per block of 256 values, unsigned, linear, uint8 times absmax/255 with an fp32 scale
    per block (as v of Adam8bit); 'fp16' / 'fp32' -- acc itself. t -- the row's updates with a nonzero gradient (int32, for the report);
    last -- the mean |move| over the elements at the row's last update (fp16, a diagnostic for the report, not a state of the update) """

    def __init__(self, n_rows, d, device='cpu', lr=0.08, eps=1e-10, acc='8bit', block=BLOCK):
        assert acc in ACC, acc
        self.d, self.block, self.lr, self.eps, self.acc = d, block, lr, eps, acc
        self.nb = (d + block - 1) // block
        self.pad = self.nb * block - d
        if acc == '8bit':
            self.s_q = torch.zeros(n_rows, d, dtype=torch.uint8, device=device)
            self.s_s = torch.zeros(n_rows, self.nb, dtype=torch.float32, device=device)
        else:
            self.a = torch.zeros(n_rows, d, dtype=torch.float16 if acc == 'fp16' else torch.float32, device=device)
        self.t = torch.zeros(n_rows, dtype=torch.int32, device=device)
        self.last = torch.zeros(n_rows, dtype=torch.float16, device=device)

    def bytes_per_row(self):
        """ the state of the update per row (the accumulator and t); the diagnostic `last` (2 B) is not counted """
        return {'8bit': self.d + self.nb * 4, 'fp16': self.d * 2, 'fp32': self.d * 4}[self.acc] + 4

    def _blocks(self, x):
        if self.pad:
            x = torch.nn.functional.pad(x, (0, self.pad))
        return x.view(x.shape[0], self.nb, self.block)

    def state(self, rows):
        """ the accumulator of the rows, (U, d) fp32 """
        if self.acc != '8bit':
            return self.a[rows].float()
        s = self._blocks(self.s_q[rows].float()) * (self.s_s[rows] / 255.0)[..., None]
        return (s * s).reshape(len(rows), -1)[:, :self.d]

    def step(self, param, rows, grad):
        """ param (N, d) bf16 (updated in place at `rows`); rows (U,) long, unique; grad (U, d) """
        if len(rows) == 0:
            return
        param[rows] = self.update(param[rows].float(), rows, grad).to(param.dtype)

    def update(self, p, rows, grad):
        """ the step on the rows' values given in fp32, p (U, d) -> the new values (U, d) fp32; only the rows with a nonzero gradient change
        (values and state) """
        g = grad.float()
        live = (g != 0).any(1)
        if not bool(live.any()):
            return p
        r, gl = rows[live], g[live]
        acc = self.state(r) + gl * gl
        self.t[r] += 1
        p = p.clone()
        mv = self.lr * gl / (acc.sqrt() + self.eps)
        p[live] = p[live] - mv
        self.last[r] = mv.abs().mean(1).to(self.last.dtype)
        if self.acc != '8bit':
            self.a[r] = acc.to(self.a.dtype)
        else:
            sb = self._blocks(acc.sqrt())
            ss = sb.amax(-1).clamp_min(1e-30)
            self.s_q[r] = torch.round(sb / ss[..., None] * 255.0).clamp(0, 255).to(torch.uint8).view(len(r), -1)[:, :self.d]
            self.s_s[r] = ss
        return p

    def step_report(self, rows):
        """ per row: the schedule-equivalent step lr / √t (the move of the t-th update at a constant |g|) and the mean |move| at the row's last
        update, (U,) fp32 each (NaN for a row never updated) """
        t = self.t[rows].double()
        nan = torch.full_like(t, float('nan'))
        return (torch.where(t > 0, self.lr / t.clamp_min(1).sqrt(), nan).float(),
                torch.where(t > 0, self.last[rows].double(), nan).float())


class RowLrSqrt:
    """ phase 5b, the √t schedule (owner 10.11) for a table kept as a parameter of a dense optimizer (train_p4 'param', the floor stand M₀):
    the row's own counter t (+1 at an optimizer step with a nonzero gradient of the row); the move of the row in this step is scaled by
    max(lr_inf, a / √t) / lr_inf -- only the rows with a / √t > lr_inf, the others untouched (byte for byte); a row with t = 0 has no moment
    and does not move. lr_inf is the table's constant lr; before() -- after the backward, before optimizer.step(); after() -- after it """

    def __init__(self, n_rows, a, lr_inf, device='cpu'):
        self.a, self.lr_inf = float(a), float(lr_inf)
        self.t = torch.zeros(n_rows, dtype=torch.int32, device=device)
        self.idx = self.f = self.old = None

    def before(self, table):
        if table.grad is not None:
            self.t += (table.grad != 0).any(1).to(torch.int32)
        lt = self.a / self.t.double().clamp_min(1).sqrt()
        self.idx = torch.nonzero((self.t > 0) & (lt > self.lr_inf)).squeeze(1)
        self.f = (lt[self.idx] / self.lr_inf).to(table.dtype)[:, None]
        self.old = table.data[self.idx].clone()

    def after(self, table):
        if len(self.idx):
            table.data[self.idx] = self.old + (table.data[self.idx] - self.old) * self.f
        self.idx = self.f = self.old = None


def split_table_adagrad(optimizer, lr, eps=1e-10):
    """ phase 5b, the rows on a sparse AdaGrad (owner 10.11, the floor stand): the table group (g['table']) taken out of the backbone's optimizer
    into its own torch.optim.Adagrad -- the sum of squared gradients per element, no decay, initial accumulator 0, wd 0; an element with a zero
    gradient neither moves nor grows its accumulator. Before the first step. -> the AdaGrad of the table """
    i = next(k for k, g in enumerate(optimizer.param_groups) if g.get('table'))
    g = optimizer.param_groups.pop(i)
    assert not any(optimizer.state.get(p) for p in g['params']), 'split_table_adagrad: before the first step'
    return torch.optim.Adagrad(g['params'], lr=float(lr), lr_decay=0.0, weight_decay=0.0, initial_accumulator_value=0.0, eps=float(eps))


QUANT = ('', 'off', 'nearest', 'stochastic')


def quantize_rows(p, mode, gen=None):
    """ phase 5a-0 (owner 07.11): rows (U, d) fp32 -> (int8 (U, d), absmax scale (U,) fp32 = absmax / 127); 'nearest' rounds to the
    nearest step, 'stochastic' rounds up with the probability of the remainder (unbiased; `gen` -- its generator) """
    scale = p.abs().amax(-1).clamp_min(1e-30) / 127.0
    x = p / scale[:, None]
    if mode == 'stochastic':
        x = torch.floor(x + torch.rand(x.shape, generator=gen, device=x.device))
    else:
        x = torch.round(x)
    return x.clamp(-127, 127).to(torch.int8), scale


class Int8Rows:
    """ phase 5a-0 (owner 07.11): the rows of an int8 rows.pt (rows_q, rows_scale), dequantized to bf16 when read -- rows[idx] as a bf16
    tensor (U, d); the whole table only through float() / to() (in chunks) """

    def __init__(self, q, scale):
        self.q, self.scale = q, scale
        self.shape = tuple(q.shape)
        self.dtype = torch.bfloat16

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, idx):
        q, s = self.q[idx], self.scale[idx]
        if q.dim() == 1:
            return (q.float() * s).to(torch.bfloat16)
        return (q.float() * s[..., None]).to(torch.bfloat16)

    def to(self, dtype=torch.bfloat16, chunk=1 << 16):
        out = torch.empty(self.shape, dtype=dtype)
        for a in range(0, self.shape[0], chunk):
            b = min(self.shape[0], a + chunk)
            out[a:b] = (self.q[a:b].float() * self.scale[a:b, None]).to(dtype)
        return out

    def float(self):
        return self.to(torch.float32)


def load_rows(path, mmap=True):
    """ the rows of a rows.pt: a bf16 tensor (N, d), or, for a table kept in int8 (phase 5a-0), an Int8Rows view of rows_q and rows_scale;
    with or without the 8-bit Adam states (phase 5a, owner 07.11: the field adam_states; a file without it -- with the states) """
    z = torch.load(path, map_location='cpu', mmap=mmap)
    if 'rows_q' in z:
        return Int8Rows(z['rows_q'], z['rows_scale'])
    return z['rows']


class RowStore:
    """ the table rows (bf16) and their 8-bit Adam on one device. Phase 5a-0 (owner 07.11), `quant`: '' -- bf16 rows (as before);
    'off' -- the int8 path with the quantization switched off (the rows kept in bf16 behind the same gather / update / write-back, the
    identity test against ''); 'nearest' / 'stochastic' -- the rows kept in int8 with a per-row absmax scale, dequantized to bf16 when
    gathered for the card, quantized back after the 8-bit Adam step with rounding to the nearest / stochastic rounding """

    def __init__(self, n_rows, d, device='cpu', init_std=0.02, lr=1e-2, seed=1234, betas=(0.9, 0.999), quant='', row_opt=None):
        """ row_opt (phase 5b, owner 10.11): None -- the 8-bit Adam (as before); a dict {'lr', 'eps', 'acc'} -- AdaGradRows """
        assert quant in QUANT, quant
        g = torch.Generator().manual_seed(seed)
        rows = torch.empty(n_rows, d, dtype=torch.bfloat16)
        for a in range(0, n_rows, 1 << 16):            # in chunks: 6M x 1856 in fp32 at once would be 44 GB
            b = min(n_rows, a + (1 << 16))
            rows[a:b] = (torch.randn(b - a, d, generator=g) * init_std).to(torch.bfloat16)
        self.n_rows, self.d, self.quant = n_rows, d, quant
        self.qgen = torch.Generator(device=device).manual_seed(seed + 7) if quant == 'stochastic' else None   # on the rows' device
        if quant in ('nearest', 'stochastic'):         # the initial rows (as drawn, in bf16) quantized once, in chunks
            self.q = torch.empty(n_rows, d, dtype=torch.int8)
            self.qs = torch.empty(n_rows, dtype=torch.float32)
            for a in range(0, n_rows, 1 << 16):
                b = min(n_rows, a + (1 << 16))
                q, qs = quantize_rows(rows[a:b].float().to(device), quant, self.qgen)
                self.q[a:b], self.qs[a:b] = q.cpu(), qs.cpu()
            self.q, self.qs = self.q.to(device), self.qs.to(device)
            self.rows = None
            del rows
        else:
            self.rows = rows.to(device)
        self.opt = Adam8bit(n_rows, d, device=device, lr=lr, betas=betas) if row_opt is None else AdaGradRows(n_rows, d, device=device, **row_opt)
        self.device = torch.device(device)
        self.lock = threading.Lock()
        self.diag = None                               # owner 07.11 (train_p4 diag_updates): (class of every row, 0 -- not selected; p4_extra_updates.UpdateCounts)

    @property
    def shape(self):
        return (self.n_rows, self.d)

    def table_bytes(self):
        """ the bytes of the rows on their device (int8 + scales, or bf16) -- without the optimizer's states """
        if self.rows is not None:
            return self.rows.numel() * self.rows.element_size()
        return self.q.numel() + self.qs.numel() * 4

    def values(self, rows):
        """ the rows at `rows` as bf16 (dequantized when kept in int8) """
        if self.rows is not None:
            return self.rows[rows]
        return (self.q[rows].float() * self.qs[rows][:, None]).to(torch.bfloat16)

    def gather(self, rows, out=None):
        with self.lock:
            if self.rows is not None:
                return torch.index_select(self.rows, 0, rows, out=out) if out is not None else self.rows[rows]
            v = self.values(rows)
            if out is None:
                return v
            out.copy_(v)
            return out

    def step(self, rows, grad):
        if self.diag is None:
            return self._step(rows, grad)
        cls_all, counts = self.diag                      # owner 07.11 (a): the selected rows' values before and after the step
        rows_d = rows.to(self.device)
        c = cls_all[rows_d]
        sel = rows_d[c > 0]
        exact = (lambda r: self.rows[r]) if self.rows is not None else (lambda r: self.q[r].float() * self.qs[r][:, None])   # as stored
        with self.lock:
            before = exact(sel).clone()
            qb = self.q[sel].clone() if self.rows is None else None
        self._step(rows, grad)
        with self.lock:
            after = exact(sel)
            qa = self.q[sel] if self.rows is None else None
        if len(sel):
            counts.observe(c[c > 0].cpu().numpy(), before.cpu(), after.cpu(), None if qb is None else qb.cpu(), None if qa is None else qa.cpu())

    def _step(self, rows, grad):
        with self.lock:
            rows, grad = rows.to(self.device), grad.to(self.device)
            if self.quant == '':
                self.opt.step(self.rows, rows, grad)
                return
            if len(rows) == 0:
                return
            p = self.opt.update(self.values(rows).float(), rows, grad)
            if self.rows is not None:                  # 'off': written back in bf16, as Adam8bit.step does
                self.rows[rows] = p.to(self.rows.dtype)
            else:
                self.q[rows], self.qs[rows] = quantize_rows(p, self.quant, self.qgen)


class StepTiming:
    """ the time of the bus inside one optimizer step (owner 27.10: the breakdown of the step if the cache misses its threshold) -- timers
    only, nothing in the arithmetic: host gather and host 8-bit Adam (wall time in their threads), the copies to and from the card (CUDA
    events on the side stream), and the time the training thread waits for a micro-batch's rows (take). Read and reset by snapshot()
    after the step has been synchronized. """

    KEYS = ('gather_ms', 'h2d_ms', 'd2h_ms', 'adam_ms', 'refresh_ms', 'wait_take_ms')

    def __init__(self, cuda):
        self.cuda, self.lock, self.ev = cuda, threading.Lock(), []
        self.acc = dict.fromkeys(self.KEYS, 0.0)

    def add(self, key, ms):
        with self.lock:
            self.acc[key] += ms

    def events(self, key):
        """ a pair of timing events for a copy on a stream: record a before, b after, then hand them to recorded() """
        if not self.cuda:
            return None, None
        return torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    def recorded(self, key, a, b):
        """ the pair is recorded on its stream: it may be timed once the stream has passed b """
        if a is not None:
            with self.lock:
                self.ev.append((key, a, b))

    def snapshot(self):
        """ the step's totals; a copy still in flight (the next step's first prefetch runs in a background thread) is timed at the next
        snapshot """
        with self.lock:
            ev, self.ev = self.ev, []
            out, self.acc = self.acc, dict.fromkeys(self.KEYS, 0.0)
        later = []
        for key, a, b in ev:
            if b.query():
                out[key] += a.elapsed_time(b)
            else:
                later.append((key, a, b))
        if later:
            with self.lock:
                self.ev = later + self.ev
        return out


def _ms(t0):
    return (time.perf_counter() - t0) * 1000.0


class Bus:
    """ the overlapped pipeline between a host RowStore and the card (double buffers, a side stream, background threads) """

    def __init__(self, store, max_rows, device):
        self.store, self.dev = store, torch.device(device)
        d = store.shape[1]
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
        self.timing = StepTiming(True)

    def _get(self, slot, rows):
        n = len(rows)
        t0 = time.perf_counter()
        self.store.gather(rows, out=self.host[slot][:n])
        self.timing.add('gather_ms', _ms(t0))
        a, b = self.timing.events('h2d_ms')
        with torch.cuda.stream(self.side):
            self.side.wait_event(self.freed[slot])
            a.record(self.side)
            self.card[slot][:n].copy_(self.host[slot][:n], non_blocking=True)
            b.record(self.side)
            self.ready[slot].record(self.side)
        self.timing.recorded('h2d_ms', a, b)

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
        t0 = time.perf_counter()
        self.f_get[slot].result()
        self.timing.add('wait_take_ms', _ms(t0))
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
            t0 = time.perf_counter()
            self.store.step(rows, grad)
            self.timing.add('adam_ms', _ms(t0))
        return self.pool.submit(run)

    def give(self, k, grad, accumulate=None):
        """ grad: (U, d) on the card, the gradient of take(k) """
        slot = k % 2
        rows = self.rows[slot]
        n = len(rows)
        main = torch.cuda.Event()
        main.record(torch.cuda.current_stream())
        done = torch.cuda.Event()
        a, b = self.timing.events('d2h_ms')
        with torch.cuda.stream(self.side):
            self.side.wait_event(main)
            a.record(self.side)
            self.host_g[slot][:n].copy_(grad.to(torch.bfloat16), non_blocking=True)
            b.record(self.side)
            done.record(self.side)
        self.timing.recorded('d2h_ms', a, b)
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


class _Now:
    """ a finished future (the synchronous CacheBus on the CPU) """

    def __init__(self, fn):
        fn()

    def result(self):
        return None


class _AfterStep:
    """ the future of CacheBus.end_step: the host update, then (once, in the caller's thread) the refresh of the card cache """

    def __init__(self, fut, after):
        self.fut, self.after = fut, after

    def result(self):
        self.fut.result()
        if self.after is not None:
            after, self.after = self.after, None
            after()


class CacheBus:
    """ Bus with a cache of hot rows ON THE CARD (owner 27.10). The cache is placement only: the host RowStore stays the table of record and
    is updated by the same 8-bit Adam as without the cache; the card holds bf16 COPIES of up to `cache_rows` rows, write-through -- after
    each optimizer step (delay 0) the cached rows the step updated, and the rows newly admitted, are copied from the host once. A micro-batch
    then reads its cached rows (hits) from the card and gathers only the misses on the host -- the values read are the same bytes as
    without the cache. Gradients go back to the host for every row, as in Bus.
    Policy, by row_id: the activations of a row = the number of micro-batches that read it, summed over the last `window` optimizer
    steps; every `every` steps the cache is re-chosen as the `cache_rows` rows with the most activations in the window, ties to the most
    recently read (LRU); evicted rows are dropped (the host has them), admitted rows are uploaded.
    On a card the transfers overlap as in Bus (pinned buffers, a side stream, background threads); on the CPU everything is synchronous
    and the "card" is host memory -- which is how the identity test runs without a GPU. Only the exact update (mem_row_delay = 0). """

    def __init__(self, store, max_rows, device, cache_rows, window=16, every=1):
        self.store, self.dev = store, torch.device(device)
        self.cuda = self.dev.type == 'cuda'
        n, d = store.shape
        self.C, self.W, self.every = int(cache_rows), int(window), int(every)
        pin = (lambda t: t.pin_memory()) if self.cuda else (lambda t: t)
        self.host = [pin(torch.empty(max_rows, d, dtype=torch.bfloat16)) for _ in range(2)]
        self.host_g = [pin(torch.empty(max_rows, d, dtype=torch.bfloat16)) for _ in range(2)]
        self.card = [torch.empty(max_rows, d, dtype=torch.bfloat16, device=self.dev) for _ in range(2)]
        self.stage = [torch.empty(max_rows, d, dtype=torch.bfloat16, device=self.dev) for _ in range(2)]
        self.cache = torch.empty(self.C, d, dtype=torch.bfloat16, device=self.dev)
        self.up_host = pin(torch.empty(self.C, d, dtype=torch.bfloat16))
        self.up_card = torch.empty(self.C, d, dtype=torch.bfloat16, device=self.dev)
        self.slot_of = torch.full((n,), -1, dtype=torch.long)         # row -> cache slot (host)
        self.row_in = torch.full((self.C,), -1, dtype=torch.long)     # cache slot -> row
        self.count = torch.zeros(n, dtype=torch.int64)                # activations over the window
        self.last = torch.zeros(n, dtype=torch.int64)                 # the last step that read the row (1-based; 0 = never)
        self.ring, self.step_reads = [], []
        self.n_step = 0
        self.rows = [None, None]
        self.split = [None, None]
        if self.cuda:
            self.ready = [torch.cuda.Event() for _ in range(2)]
            self.freed = [torch.cuda.Event() for _ in range(2)]
            self.uploaded = None
            self.side = torch.cuda.Stream(self.dev)
            self.pool = ThreadPoolExecutor(max_workers=3)
        self.f_get = [None, None]
        self.f_put = [None, None]
        self.bytes_h2d = self.bytes_d2h = 0
        self.reads = self.hits = self.uploads = 0                     # totals
        self.step_hits = self.step_reads_n = 0                        # the current optimizer step
        self.last_step_hit = 0.0
        self.timing = StepTiming(self.cuda)

    # ---- reads
    def _get(self, slot, rows, hit_pos, hit_slot, miss_pos):
        nm = len(miss_pos)
        if nm:
            t0 = time.perf_counter()
            self.store.gather(rows[miss_pos], out=self.host[slot][:nm])
            self.timing.add('gather_ms', _ms(t0))
        a, b = self.timing.events('h2d_ms')
        ctx = torch.cuda.stream(self.side) if self.cuda else _nullctx()
        with ctx:
            if self.cuda:
                self.side.wait_event(self.freed[slot])
                a.record(self.side)
            if nm:
                self.stage[slot][:nm].copy_(self.host[slot][:nm], non_blocking=self.cuda)
                self.card[slot].index_copy_(0, miss_pos.to(self.dev), self.stage[slot][:nm])
            if len(hit_pos):
                self.card[slot].index_copy_(0, hit_pos.to(self.dev), self.cache.index_select(0, hit_slot.to(self.dev)))
            if self.cuda:
                b.record(self.side)
                self.ready[slot].record(self.side)
        self.timing.recorded('h2d_ms', a, b)

    def prefetch(self, k, rows):
        """ rows: (U,) long on the host, unique -- the rows of micro-batch k """
        slot = k % 2
        for f in (self.f_put[slot], self.f_get[slot]):
            if f is not None:
                f.result()
        self.rows[slot] = rows
        self.step_reads.append(rows)
        s = self.slot_of[rows]
        hit = s >= 0
        hit_pos, miss_pos = hit.nonzero().squeeze(1), (~hit).nonzero().squeeze(1)
        nh = len(hit_pos)
        self.reads += len(rows); self.hits += nh
        self.step_reads_n += len(rows); self.step_hits += nh
        self.bytes_h2d += len(miss_pos) * self.host[slot].shape[1] * 2
        args = (slot, rows, hit_pos, s[hit_pos], miss_pos)
        self.f_get[slot] = self.pool.submit(self._get, *args) if self.cuda else _Now(lambda: self._get(*args))

    def wait_get(self, k):
        self.f_get[k % 2].result()

    def take(self, k):
        slot = k % 2
        t0 = time.perf_counter()
        self.f_get[slot].result()
        self.timing.add('wait_take_ms', _ms(t0))
        n = len(self.rows[slot])
        if not self.cuda:
            return self.card[slot][:n].clone().requires_grad_(True)
        torch.cuda.current_stream().wait_event(self.ready[slot])
        return self.card[slot][:n].detach().requires_grad_(True)

    # ---- gradients and the update (as Bus)
    def _put(self, slot, rows, done, accumulate):
        if done is not None:
            done.synchronize()
        n = len(rows)
        if accumulate is None:
            self.store.step(rows, self.host_g[slot][:n])
        else:
            accumulate.add(rows, self.host_g[slot][:n].clone())

    def give(self, k, grad, accumulate=None):
        slot = k % 2
        rows = self.rows[slot]
        n = len(rows)
        self.bytes_d2h += n * self.host_g[slot].shape[1] * 2
        if not self.cuda:
            self.host_g[slot][:n].copy_(grad.to(torch.bfloat16))
            self.f_put[slot] = _Now(lambda: self._put(slot, rows, None, accumulate))
            return
        main = torch.cuda.Event()
        main.record(torch.cuda.current_stream())
        done = torch.cuda.Event()
        a, b = self.timing.events('d2h_ms')
        with torch.cuda.stream(self.side):
            self.side.wait_event(main)
            a.record(self.side)
            self.host_g[slot][:n].copy_(grad.to(torch.bfloat16), non_blocking=True)
            b.record(self.side)
            done.record(self.side)
        self.timing.recorded('d2h_ms', a, b)
        grad.record_stream(self.side)
        self.freed[slot].record(torch.cuda.current_stream())
        self.f_put[slot] = self.pool.submit(self._put, slot, rows, done, accumulate)

    def end_step(self, accumulate):
        """ one 8-bit Adam step over the step's rows on the host -> a future; its result() also refreshes the card cache """
        pending = [f for f in self.f_put if f is not None]
        box = {}

        def run():
            for f in pending:
                f.result()
            rows, grad = accumulate.total()
            t0 = time.perf_counter()
            self.store.step(rows, grad)
            self.timing.add('adam_ms', _ms(t0))
            box['rows'] = rows
        fut = self.pool.submit(run) if self.cuda else _Now(run)
        def after():
            t0 = time.perf_counter()
            self._refresh(box['rows'])
            self.timing.add('refresh_ms', _ms(t0))
        return _AfterStep(fut, after)

    # ---- the cache
    def _refresh(self, updated):
        """ after the host update of a step and before the next step's first read: the window counts, the policy, the uploads """
        self.n_step += 1
        if self.step_reads:
            u, c = torch.unique(torch.cat(self.step_reads), return_counts=True)
            self.count[u] += c
            self.last[u] = self.n_step
            self.ring.append((u, c))
            if len(self.ring) > self.W:
                u0, c0 = self.ring.pop(0)
                self.count[u0] -= c0
        self.step_reads = []
        self.last_step_hit = self.step_hits / max(1, self.step_reads_n)
        self.step_hits = self.step_reads_n = 0
        admitted = torch.empty(0, dtype=torch.long)
        stale = None
        if self.n_step % self.every == 0:
            cand = (self.count > 0).nonzero().squeeze(1)
            if len(cand) > self.C:
                key = self.count[cand] * (1 << 32) + self.last[cand]          # most activations, then the most recent
                cand = cand[torch.topk(key, self.C, sorted=False).indices]
            keep = torch.zeros(len(self.slot_of), dtype=torch.bool)
            keep[cand] = True
            held = self.row_in >= 0
            out = held & ~keep[self.row_in.clamp_min(0)]
            self.slot_of[self.row_in[out]] = -1
            self.row_in[out] = -1
            stale = updated[self.slot_of[updated] >= 0]                       # kept cached rows the step changed
            admitted = cand[self.slot_of[cand] < 0]
            free = (self.row_in < 0).nonzero().squeeze(1)[:len(admitted)]
            self.slot_of[admitted] = free
            self.row_in[free] = admitted
        if stale is None:
            stale = updated[self.slot_of[updated] >= 0]                       # cached rows the step changed
        up = torch.cat([stale, admitted])
        if len(up):
            self._upload(up, self.slot_of[up])

    def _upload(self, rows, slots):
        n = len(rows)
        if self.cuda and self.uploaded is not None:
            self.uploaded.synchronize()                                       # the pinned buffer of the last upload is free
        self.store.gather(rows, out=self.up_host[:n])
        ctx = torch.cuda.stream(self.side) if self.cuda else _nullctx()
        with ctx:
            self.up_card[:n].copy_(self.up_host[:n], non_blocking=self.cuda)
            self.cache.index_copy_(0, slots.to(self.dev), self.up_card[:n])
            if self.cuda:
                self.uploaded = torch.cuda.Event()
                self.uploaded.record(self.side)
        self.uploads += n
        self.bytes_h2d += n * self.cache.shape[1] * 2

    def hit_rate(self):
        return self.hits / max(1, self.reads)

    def drain(self):
        for f in self.f_put + self.f_get:
            if f is not None:
                f.result()
        if self.cuda:
            torch.cuda.synchronize()


class _nullctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False
