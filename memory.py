"""
Engram-lite (docs/DESIGN.md section 3): knowledge in a hashed n-gram table instead of in
the weights.

At position t the key is a suffix n-gram of token ids, g_n(t) = (x_{t-n+1}, ..., x_t), for
n in {2, 3}; each n-gram is hashed by K independent heads into its own table, the retrieved
rows are concatenated, projected to a key and a value, gated against the hidden state, and
added back through a depthwise causal convolution that starts at zero.

Why this addresses anything on bioS: a person's full name is a fixed token sequence, so on
the last token of the name the 3-gram *is* the person -- an exact address, O(1), with no
attention involved.  That is what phase 1 measures the capacity of.  (And it is why the
phase must run on the 8192 vocabulary: at 2048 the name spreads over more tokens and the
3-gram stops being an address. See docs/PLAN.md.)

One consequence of the zero-initialised conv is worth knowing before reading a log: at the
very first step no gradient reaches the tables at all (the conv is the only path out of the
memory, and it is zero), so `grad_norm_tables` starts at exactly 0 and becomes non-zero once
the conv itself has moved. That is the identity-at-start property working, not a dead table.

Two deliberate deviations from the spec text, both documented in docs/STATUS.md:

* Hash multipliers are odd 40-bit numbers, not 64-bit.  With a vocabulary under 2^13 and
  n <= 3 the products then stay below 2^54, so the arithmetic never overflows int64 -- a
  64-bit multiplier would rely on wrap-around, which is not guaranteed by torch.
* FLOPs are counted with the repo-wide 6*in*out convention (forward + backward), not the
  forward-only count in the spec, so that the numbers are comparable with the backbone.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

def _is_prime(n):
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    f = 3
    while f * f <= n:
        if n % f == 0:
            return False
        f += 2
    return n

def _prime_at_most(n):
    """ The largest prime <= n; table sizes are prime so that the modulo mixes the high
    bits of the hash rather than aliasing on a power of two. """
    n = max(2, int(n))
    while not _is_prime(n):
        n -= 1
    return n

def table_sizes(mem_params, n_tables, mem_dim):
    """ Split a parameter budget evenly over the tables: each gets a prime number of rows
    of `mem_dim` each.  Returns (sizes, actual_params). """
    rows_total = max(n_tables, int(mem_params) // int(mem_dim))
    per_table = max(2, rows_total // n_tables)
    sizes = [_prime_at_most(per_table)] * n_tables
    return sizes, sum(sizes) * mem_dim

def rms_norm(x, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)

class HashedMemory(nn.Module):
    """ The whole memory: tables, hashes, projections, gate and the zero-initialised conv.

    One flat table of shape (sum of sizes, mem_dim) with per-head offsets, so a lookup is a
    single embedding gather instead of 2K of them.
    """

    def __init__(self, config):
        super().__init__()
        self.n_embd = config.n_embd
        self.mem_dim = config.mem_dim
        # The key (01.10): 'ngram' -- the suffix n-grams of the tokens, the Engram key;
        # 'name' -- the ORACLE key of the diagnostic arm R6': the first three tokens of the last
        # name seen in the current document, the same in a biography and in a question by
        # construction. Every table then is a 3-gram head over that triple.
        self.key = getattr(config, 'mem_key', 'ngram')
        assert self.key in ('ngram', 'name'), self.key
        self.ngrams = (3,) if self.key == 'name' else tuple(config.mem_ngrams)
        self.heads = config.mem_heads
        self.specs = [(n, k) for n in self.ngrams for k in range(self.heads)]
        n_tables = len(self.specs)

        sizes, self.mem_param_count = table_sizes(config.mem_params, n_tables, self.mem_dim)
        offsets = [0]
        for s in sizes[:-1]:
            offsets.append(offsets[-1] + s)
        self.register_buffer('sizes', torch.tensor(sizes, dtype=torch.long), persistent=True)
        self.register_buffer('offsets', torch.tensor(offsets, dtype=torch.long), persistent=True)

        # hash parameters: fixed for the life of the model, saved with it so that a resumed
        # run addresses the same rows
        g = torch.Generator().manual_seed(config.mem_seed)
        max_n = max(self.ngrams)
        mult = torch.randint(1 << 20, 1 << 40, (n_tables, max_n), generator=g) | 1  # odd
        bias = torch.randint(0, 1 << 40, (n_tables,), generator=g)
        self.register_buffer('mult', mult, persistent=True)
        self.register_buffer('bias', bias, persistent=True)
        self.pad_id = config.mem_pad_id
        if self.key == 'name':
            # codes of the first three tokens of every name of the stand, filled by train.py from
            # the data; a buffer, so a checkpoint carries its oracle with it
            self.vocab = config.vocab_size
            self.register_buffer('names', torch.zeros(max(1, getattr(config, 'mem_name_count', 0)),
                                                      dtype=torch.long), persistent=True)

        # mem_ref (01.10): two points of deepseek-ai/Engram engram_demo_v1.py adopted by the
        # owner -- the rows start from N(0, 1) (nn.Embedding's default there), and the gate
        # goes through sign(g)·sqrt|g| before the sigmoid. Off, the module is bit for bit the
        # one of R4' and the phases before.
        self.ref = getattr(config, 'mem_ref', False)
        self.table = nn.Parameter(torch.empty(sum(sizes), self.mem_dim))
        nn.init.normal_(self.table, mean=0.0, std=1.0 if self.ref else 0.02)

        wide = n_tables * self.mem_dim
        self.w_k = nn.Linear(wide, self.n_embd, bias=False)
        self.w_v = nn.Linear(wide, self.n_embd, bias=False)
        # seeded here rather than by GPT._init_weights, which has already run by now
        for lin in (self.w_k, self.w_v):
            nn.init.normal_(lin.weight, mean=0.0, std=0.02)
        # Two ways to start from the identity. Phase 1-3 (`mem_conv=True`): a depthwise causal
        # conv, zero initialised, then SiLU (tests/test_memory.py). The revision of 29.09
        # (`mem_conv=False`, REVISION_2909 section 4.1): no conv at all, W_V = 0, and the
        # module adds alpha * v straight to the residual. The difference is not cosmetic:
        # behind a zero conv nothing but the conv gets a gradient at step 0; with W_V = 0 it
        # is W_V that moves first. The conv of Engram is deliberately not reproduced here
        # (a deviation, recorded in STATUS.md).
        self.use_conv = getattr(config, 'mem_conv', True)
        if self.use_conv:
            self.conv = nn.Conv1d(self.n_embd, self.n_embd, kernel_size=4, dilation=3,
                                  groups=self.n_embd, bias=False)
            nn.init.zeros_(self.conv.weight)
            self.conv_pad = (4 - 1) * 3
        else:
            assert not getattr(config, 'mem_reread', False), \
                'arm D (per-pass conv and gate) exists only with the conv'
            nn.init.zeros_(self.w_v.weight)

        # Arm D of phase 3 (docs/PHASE3.md): the same table is re-read on every loop pass,
        # and each pass gets its own gate and its own conv -- the lookup returns the same
        # vector every time, so the only thing left to learn is *when* to trust it.  The
        # gate carries no weights of its own (alpha is a similarity), hence a per-iteration
        # shift inside the sigmoid; that keeps arm D at the parameter budget the spec gives
        # it (+1027 of 1.18M here) instead of the +131K a projection per iteration would
        # cost.  Everything is zero-initialised, so at step 0 arm D is arm C bit for bit,
        # and nothing is built at all unless the arm asks for it: the state_dict of arms
        # B and C stays what it was.
        extra = max(0, getattr(config, 'loop_iters', 1) - 1) \
            if getattr(config, 'mem_reread', False) else 0
        if extra:
            self.conv_loop = nn.ModuleList(
                nn.Conv1d(self.n_embd, self.n_embd, kernel_size=4, dilation=3,
                          groups=self.n_embd, bias=False) for _ in range(extra))
            for c in self.conv_loop:
                nn.init.zeros_(c.weight)
            self.gate_bias = nn.Parameter(torch.zeros(extra + 1))

    def table_parameters(self):
        """ The rows themselves; they get their own optimizer group (lr x5, no decay). """
        return [self.table]

    def hash_indices(self, idx):
        """ (B, T) token ids -> (B, T, n_tables) rows of the flat table. """
        B, T = idx.shape
        idx = idx.to(torch.long)
        out = []
        for j, (n, _k) in enumerate(self.specs):
            padded = F.pad(idx, (n - 1, 0), value=self.pad_id)
            acc = torch.zeros_like(idx)
            for i in range(n):
                acc = acc + self.mult[j, i] * padded[:, i:i + T]
            acc = torch.bitwise_xor(acc, self.bias[j])
            out.append(acc % self.sizes[j] + self.offsets[j])
        return torch.stack(out, dim=-1)

    def set_names(self, name_ids):
        """ name_ids: per person, its token ids; the key is the first three. """
        codes = sorted({self._code(*[int(t) for t in ids[:3]]) for ids in name_ids})
        assert len(codes) == len(self.names), (len(codes), len(self.names))
        self.names.copy_(torch.tensor(codes, dtype=torch.long))

    def _code(self, a, b, c):
        return (a * self.vocab + b) * self.vocab + c

    def name_rows(self, idx):
        """ (rows (B,T,n_tables), valid (B,T)): at every position the rows of the last name
        that ended at or before it in the current document (documents are cut at pad_id = EOT);
        positions with no name yet are invalid and read nothing. """
        B, T = idx.shape
        x = idx.to(torch.long)
        p = F.pad(x, (2, 0), value=self.pad_id)
        code = (p[:, :-2] * self.vocab + p[:, 1:-1]) * self.vocab + p[:, 2:]
        is_name = torch.isin(code, self.names)
        pos = torch.arange(T, device=x.device).expand(B, T)
        last = torch.where(is_name, pos, torch.full_like(pos, -1)).cummax(1).values
        last_eot = torch.where(x == self.pad_id, pos, torch.full_like(pos, -1)).cummax(1).values
        valid = last > last_eot
        rows = self.hash_indices(idx)                                # (B,T,n_tables)
        at = last.clamp_min(0).unsqueeze(-1).expand_as(rows)
        return rows.gather(1, at), valid

    def forward(self, h, idx, it=0):
        """ `it` is the loop iteration, and matters only for arm D (`mem_reread`), where
        every pass has its own gate shift and conv.  Past the iterations the module was
        built with, the last set is reused -- the same rule the block's LayerNorms follow,
        so a model trained at 3 iterations can be evaluated at 4. """
        if self.key == 'name':
            idx_rows, valid = self.name_rows(idx)
            rows = F.embedding(idx_rows, self.table) * valid[..., None, None].to(self.table.dtype)
        else:
            rows = F.embedding(self.hash_indices(idx), self.table)  # (B,T,n_tables,d_mem)
        e = rows.flatten(2)
        k = self.w_k(e)
        v = self.w_v(e)
        gate = (rms_norm(h) * rms_norm(k)).sum(-1, keepdim=True) / math.sqrt(self.n_embd)
        if self.ref:
            gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        if hasattr(self, 'gate_bias'):
            gate = gate + self.gate_bias[min(it, len(self.gate_bias) - 1)]
        m = torch.sigmoid(gate) * v
        if not self.use_conv:
            return h + m
        conv = self.conv if it == 0 or not hasattr(self, 'conv_loop') \
            else self.conv_loop[min(it, len(self.conv_loop)) - 1]
        m = F.pad(m.transpose(1, 2), (self.conv_pad, 0))
        m = F.silu(conv(m)).transpose(1, 2)
        return h + m

    def flops_per_token(self):
        """ Lookups are free; the projections and the conv are not. 6*in*out is the
        repo-wide forward+backward convention (flops.py). """
        wide = len(self.specs) * self.mem_dim
        return 2 * 6 * wide * self.n_embd + (6 * self.n_embd * 4 if self.use_conv else 0)

    def extra_repr(self):
        return (f"tables={len(self.specs)} (n={self.ngrams}, K={self.heads}), "
                f"rows={int(self.sizes.sum())}, dim={self.mem_dim}, "
                f"params={self.mem_param_count:,}")

class LatentMemory(nn.Module):
    """ Step 3 (docs/STEP3.md section 1): a flat key-value memory read by a LATENT query.

        q   = W_q · RMSNorm(h)                  d -> d_k
        s   = q · Kᵀ / √d_k                     K: N × d_k
        I   = topk(s, k);  w = softmax(s[I])    softmax over the chosen k only
        m   = Σ w_i V[I_i]                      V: N × d_v
        α   = σ(sign(g)·√|g|),  g = RMSNorm(h)·RMSNorm(W_g m) / √d     (the gate of mem_ref)
        h  <- h + α · W_o m                     W_o = 0 at the start: identity

    The key is whatever the model makes of its hidden state -- no token n-gram and no oracle,
    which is the whole point of the step. K, V are the "tables" (own optimizer group, lr x5,
    no decay); W_q, W_g, W_o follow the common config. Init (spec): K ~ N(0, 1/√d_k) (std),
    V ~ N(0, 1), W_q, W_g ~ N(0, 0.02), W_o = 0.

    `trace`: None in training; a list, and every call appends what the metrics of section 3.1
    and the logs need -- the pass, the query, the chosen slots and α (all detached).
    """

    key = 'latent'

    def __init__(self, config):
        super().__init__()
        self.n_embd = config.n_embd
        self.slots = config.lmem_slots
        self.dk = config.lmem_dk
        self.dv = config.lmem_dv
        self.topk = config.lmem_topk
        self.K = nn.Parameter(torch.randn(self.slots, self.dk) / math.sqrt(self.dk))
        self.V = nn.Parameter(torch.randn(self.slots, self.dv))
        self.w_q = nn.Linear(self.n_embd, self.dk, bias=False)
        self.w_g = nn.Linear(self.dv, self.n_embd, bias=False)
        self.w_o = nn.Linear(self.dv, self.n_embd, bias=False)
        nn.init.normal_(self.w_q.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.w_g.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.w_o.weight)
        self.mem_param_count = self.K.numel() + self.V.numel()
        self.trace = None

    def table_parameters(self):
        return [self.K, self.V]

    def read(self, h):
        """ -> (q, slot indices (..., k), weights (..., k), m) """
        q = self.w_q(rms_norm(h))
        s = q @ self.K.t() / math.sqrt(self.dk)
        top = s.topk(self.topk, dim=-1)
        w = torch.softmax(top.values, dim=-1)
        m = (w.unsqueeze(-1) * self.V[top.indices]).sum(-2)
        return q, top.indices, w, m

    def forward(self, h, idx=None, it=0):
        q, ind, w, m = self.read(h)
        g = (rms_norm(h) * rms_norm(self.w_g(m))).sum(-1, keepdim=True) / math.sqrt(self.n_embd)
        alpha = torch.sigmoid(g.abs().clamp_min(1e-6).sqrt() * g.sign())
        if self.trace is not None:
            self.trace.append({'it': it, 'q': q.detach(), 'idx': ind.detach(),
                               'alpha': alpha.detach().squeeze(-1)})
        return h + alpha * self.w_o(m)

    def flops_per_token(self):
        """ 6*in*out per matmul (flops.py): W_q, the scores against all N keys, the mix of k
        values, W_g and W_o. """
        return 6 * (self.n_embd * self.dk + self.dk * self.slots + self.topk * self.dv
                    + 2 * self.dv * self.n_embd)

    def extra_repr(self):
        return (f"slots={self.slots}, d_k={self.dk}, d_v={self.dv}, top-k={self.topk}, "
                f"params K+V={self.mem_param_count:,}")


class FixedKeyMemory(nn.Module):
    """ Arm M4 (docs/STEP3.md section 8, owner's decisions of 03.10): FIXED random unit keys, a
    full softmax over all of them with a learned temperature, learned values.

        q  = normalize(W_q · RMSNorm(h))          d -> d_k
        w  = softmax(q · Kᵀ / τ)                  K: N × d_k unit rows, a buffer (no gradient)
        m  = w · V                                V: N × d_v, N(0, 1), lr x5, no decay
        α  = σ(sign(g)·√|g|),  g = RMSNorm(h)·RMSNorm(W_g m) / √d
        h <- h + α · W_o m                        W_o = 0 at the start

    τ is learned as log τ (init log lmem_tau = log 0.05), common optimizer config. The keys and
    the initial DIRECTION of W_q are exactly those of the read pre-check (eval/diag_step3b.py,
    generator seed 0: W_q drawn first, then the keys), so that at init the read is the one the
    pre-check measured; W_q is scaled to std 0.02 (normalisation of q makes the scale moot).
    The trace carries the normalised query and its top-k slots (lmem_topk, for the slot logs).
    """

    key = 'latent'

    def __init__(self, config):
        super().__init__()
        self.n_embd = config.n_embd
        self.slots = config.lmem_slots
        self.dk = config.lmem_dk
        self.dv = config.lmem_dv
        self.topk = config.lmem_topk
        g = torch.Generator().manual_seed(0)
        w_q = torch.randn(self.n_embd, self.dk, generator=g)
        keys = F.normalize(torch.randn(self.slots, self.dk, generator=g), dim=-1)
        self.register_buffer('K', keys, persistent=True)
        self.w_q = nn.Linear(self.n_embd, self.dk, bias=False)
        # M5 (owner, 03.10): the whole addressing frozen -- W_q is exactly the pre-check matrix
        # and τ stays at lmem_tau; only V, W_g, W_o learn
        self.frozen_addr = getattr(config, 'lmem_frozen_addr', False)
        with torch.no_grad():
            self.w_q.weight.copy_(w_q.t() if self.frozen_addr else 0.02 * w_q.t())
        self.log_tau = nn.Parameter(torch.tensor(math.log(config.lmem_tau)))
        if self.frozen_addr:
            self.w_q.weight.requires_grad_(False)
            self.log_tau.requires_grad_(False)
        self.V = nn.Parameter(torch.randn(self.slots, self.dv))
        self.w_g = nn.Linear(self.dv, self.n_embd, bias=False)
        self.w_o = nn.Linear(self.dv, self.n_embd, bias=False)
        nn.init.normal_(self.w_g.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.w_o.weight)
        self.mem_param_count = self.V.numel()
        self.trace = None

    def table_parameters(self):
        return [self.V]

    def query(self, h):
        return F.normalize(self.w_q(rms_norm(h)), dim=-1)

    def weights(self, q):
        """ normalised queries (..., d_k) -> read weights (..., N) """
        return torch.softmax((q @ self.K.t().to(q.dtype)) / self.log_tau.exp().to(q.dtype), dim=-1)

    def forward(self, h, idx=None, it=0):
        q = self.query(h)
        w = self.weights(q)
        m = w @ self.V.to(w.dtype)
        g = (rms_norm(h) * rms_norm(self.w_g(m))).sum(-1, keepdim=True) / math.sqrt(self.n_embd)
        alpha = torch.sigmoid(g.abs().clamp_min(1e-6).sqrt() * g.sign())
        if self.trace is not None:
            self.trace.append({'it': it, 'q': q.detach(),
                               'idx': w.detach().topk(self.topk, dim=-1).indices,
                               'alpha': alpha.detach().squeeze(-1)})
        return h + alpha * self.w_o(m)

    def flops_per_token(self):
        return 6 * (self.n_embd * self.dk + self.dk * self.slots + self.slots * self.dv
                    + 2 * self.dv * self.n_embd)

    def extra_repr(self):
        return (f"fixed keys={self.slots}x{self.dk}, d_v={self.dv}, full softmax, "
                f"tau0={self.log_tau.exp().item():.3f}, params V={self.mem_param_count:,}")


class PersonMemory(nn.Module):
    """ Phase 3.5, arms C and C′ (docs/PHASE35.md section 2.1): ORACLE memory with one row per
    person, the row index being the person's id in the generator.

        e  = V[id]·valid                          V: N × d_v, N(0, 1), lr x5, no decay
        α  = σ(sign(g)·√|g|),  g = RMSNorm(h)·RMSNorm(W_g e) / √d     (the gate of mem_ref)
        h <- h + α · W_o e                        W_o = 0 at the start: identity

    The id at a position is that of the last name seen in the current document (documents are
    cut at pad_id = EOT), as in R6′; positions with no name yet read nothing. A name is
    recognised by its SHORTEST UNIQUE PREFIX of at least three tokens: the exact first-three-token
    code of R6′ stops being injective at 320K (15 collisions on N320000_s1), the first four tokens
    are injective there, and no name is a prefix of another. So the map name -> id is a perfect
    hash -- no collisions by construction, checked in set_names. Codes are base-vocab numbers of
    the prefix, times 8 plus its length, so prefixes of different lengths never collide; with an
    8192 vocabulary a four-token code takes 52 bits.

    The trace (None in training) carries, per call: the pass, the row read `q` (= e, the memory's
    output before the projections: acc@1 "by m"), the id as a one-slot `idx`, α and the
    contribution ratio ‖α·W_o e‖/‖h‖ -- NaN where nothing is read, so that the logs average over
    positions that have an address.
    """

    key = 'person'
    MAX_PREFIX = 4

    def __init__(self, config):
        super().__init__()
        self.n_embd = config.n_embd
        self.dv = config.mem_dim
        self.slots = int(getattr(config, 'mem_name_count', 0))
        assert self.slots > 0, 'mem_kind="person" needs mem_name_count (the N of the stand)'
        assert not getattr(config, 'mem_reread', False), 'arms C, C′ read the memory once'
        self.vocab = config.vocab_size
        self.pad_id = config.mem_pad_id
        assert self.vocab ** self.MAX_PREFIX < 1 << 59, 'prefix codes would overflow int64'
        # filled by set_names from the data; buffers, so a checkpoint carries its oracle
        self.register_buffer('codes', torch.zeros(self.slots, dtype=torch.long), persistent=True)
        self.register_buffer('ids', torch.zeros(self.slots, dtype=torch.long), persistent=True)
        g = torch.Generator().manual_seed(config.mem_seed)
        self.table = nn.Parameter(torch.randn(self.slots, self.dv, generator=g))
        self.w_g = nn.Linear(self.dv, self.n_embd, bias=False)
        self.w_o = nn.Linear(self.dv, self.n_embd, bias=False)
        nn.init.normal_(self.w_g.weight, mean=0.0, std=0.02, generator=g)
        nn.init.zeros_(self.w_o.weight)
        self.mem_param_count = self.table.numel()
        self.trace = None

    def table_parameters(self):
        return [self.table]

    def _prefix_code(self, toks):
        c = 0
        for t in toks:
            c = c * self.vocab + int(t)
        return c * 8 + len(toks)

    def set_names(self, name_ids):
        """ name_ids: per person (in generator order), its token ids. """
        names = [tuple(int(t) for t in ids) for ids in name_ids]
        assert len(names) == self.slots, (len(names), self.slots)
        count = {}
        for nm in names:
            for n in range(3, min(len(nm), self.MAX_PREFIX) + 1):
                count[nm[:n]] = count.get(nm[:n], 0) + 1
        keys = []
        for i, nm in enumerate(names):
            n = next((n for n in range(3, min(len(nm), self.MAX_PREFIX) + 1)
                      if count[nm[:n]] == 1), None)
            assert n is not None, f'person {i}: no unique prefix of 3..{self.MAX_PREFIX} tokens'
            keys.append((self._prefix_code(nm[:n]), i))
        keys.sort()
        self.codes.copy_(torch.tensor([k for k, _ in keys], dtype=torch.long))
        self.ids.copy_(torch.tensor([i for _, i in keys], dtype=torch.long))

    def person_rows(self, idx):
        """ (ids (B,T), valid (B,T)): at every position the id of the last name recognised at
        or before it in the current document. """
        B, T = idx.shape
        x = idx.to(torch.long)
        pos = torch.arange(T, device=x.device).expand(B, T)
        hit_id = torch.full_like(x, -1)
        for n in range(3, self.MAX_PREFIX + 1):         # longer prefixes win
            p = F.pad(x, (n - 1, 0), value=self.pad_id)
            c = torch.zeros_like(x)
            for j in range(n):
                c = c * self.vocab + p[:, j:j + T]
            c = c * 8 + n
            at = torch.searchsorted(self.codes, c).clamp_max(self.slots - 1)
            match = (self.codes[at] == c) & (pos >= n - 1)
            hit_id = torch.where(match, self.ids[at], hit_id)
        is_name = hit_id >= 0
        last = torch.where(is_name, pos, torch.full_like(pos, -1)).cummax(1).values
        last_eot = torch.where(x == self.pad_id, pos, torch.full_like(pos, -1)).cummax(1).values
        valid = last > last_eot
        ids = hit_id.gather(1, last.clamp_min(0))
        return ids.clamp_min(0), valid

    def forward(self, h, idx, it=0):
        ids, valid = self.person_rows(idx)
        e = F.embedding(ids, self.table) * valid[..., None].to(self.table.dtype)
        g = (rms_norm(h) * rms_norm(self.w_g(e))).sum(-1, keepdim=True) / math.sqrt(self.n_embd)
        alpha = torch.sigmoid(g.abs().clamp_min(1e-6).sqrt() * g.sign())
        out = alpha * self.w_o(e)
        if self.trace is not None:
            nan = torch.full_like(alpha.squeeze(-1), float('nan'))
            ratio = out.norm(dim=-1) / h.norm(dim=-1).clamp_min(1e-12)
            self.trace.append({'it': it, 'q': e.detach(), 'idx': ids.detach()[..., None],
                               'alpha': torch.where(valid, alpha.squeeze(-1), nan).detach(),
                               'contrib': torch.where(valid, ratio, nan).detach(),
                               'valid': valid.detach()})
        return h + out

    def flops_per_token(self):
        """ The lookup is free; W_g and W_o are not (6*in*out, flops.py). """
        return 2 * 6 * self.dv * self.n_embd

    def extra_repr(self):
        return (f"rows={self.slots} (one per person), d_v={self.dv}, "
                f"params={self.mem_param_count:,}")


class _ScaleGrad(torch.autograd.Function):
    """ identity forward; backward -- the gradient times w (phase 4b, arm M-std-al-w, owner 17.10) """

    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(w)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        (w,) = ctx.saved_tensors
        return g * w, None


class IndexMemory(nn.Module):
    """ Step 4 (docs/INDEX.md), arms I-sum and I-att: the address without an oracle. The rows are the
    admitted token n-grams of an inverted index (textindex.py, data/bios/index_build.py): row_id =
    term_id, the rank of the key's code. Everything up to the rows is deterministic and computed from
    the tokens before the read; the candidates of position t are the rows of the admitted keys whose
    n-gram ended at or before t inside its document, each row once (textindex.candidates_torch).

        I-sum ('sum'):  m_t = Σ_{i ∈ cand(t)} V[i]                     -- read after block 1 of pass 1
        I-att ('att'):  q_t = W_q·RMSNorm(h_t),  w = softmax(q_t·K_cand(t) / √d_v) over the candidates only,
                        m_t = Σ w_i V[i]       -- query at the end of pass 1, injection before pass 2
                        (mem_pass=1, mem_layers=(0,): the h the memory is given IS the end of pass 1)
        then, as arms C/C′:  α = σ(sign(g)·√|g|), g = RMSNorm(h)·RMSNorm(W_g m)/√d,  h <- h + α·W_o m

    V ~ N(0, 1) and, for I-att, the keys K ~ N(0, 1) (a key is part of its row: lr ×5, no decay, both in
    table_parameters); W_g ~ N(0, 0.02), W_o = 0, W_q ~ N(0, 0.02). A position with no candidate reads
    nothing. `row_class` (the class of each row by the generator) is for the logs only -- the read never
    uses it. `remap` (None in training) is the evaluation hook of the row swap: a (rows,) long tensor
    applied to the candidate rows before the read, or a pair (src, dst) of (B, K) tensors -- per batch
    row, candidate row src[b, k] is read as dst[b, k] (padding -2).
    """

    key = 'index'
    REC_EDGES = (1, 2, 3, 5, 9, 17, 33)     # bucket k: REC_EDGES[k-1] <= t - t_i < REC_EDGES[k]

    def __init__(self, config):
        super().__init__()
        from textindex import NMAX
        self.n_embd = config.n_embd
        self.dv = config.mem_dim
        self.slots = int(getattr(config, 'mem_index_rows', 0))
        assert self.slots > 0, 'mem_kind="index" needs mem_index_rows (the size of the index)'
        assert not getattr(config, 'mem_reread', False), 'arms I-sum, I-att read the memory once'
        self.read = getattr(config, 'mem_index_read', 'att')
        assert self.read in ('sum', 'att'), self.read
        self.vocab = config.vocab_size
        self.pad_id = config.mem_pad_id
        self.nmax = NMAX
        # filled by set_index from the stand's index; buffers, so a checkpoint carries its index
        # step 6 (docs/KEYS.md): the key rule ('r0' token n-grams, 'r1' word n-grams with the lexicon in buffers) and the alias
        # table -- `n_codes` admitted codes, `code_row` the row of each (several codes, one row); with no aliases code = row
        self.key_rule = getattr(config, 'mem_key_rule', 'r0')
        assert self.key_rule in ('r0', 'r1'), self.key_rule
        self.n_codes = int(getattr(config, 'mem_index_codes', 0)) or self.slots
        self.aliased = self.n_codes != self.slots or self.key_rule == 'r1'
        self.register_buffer('codes', torch.zeros(self.n_codes, dtype=torch.long), persistent=True)
        if self.aliased:
            self.register_buffer('code_row', torch.arange(self.n_codes, dtype=torch.long) % max(self.slots, 1), persistent=True)
        assert not (self.aliased and getattr(config, 'mem_index_max', False)), 'I-att-max is defined for r0 without aliases'
        if self.key_rule == 'r1':
            self.wk_words = int(config.mem_wk_words)
            self.wk_hashed = bool(getattr(config, 'mem_wk_hashed', False))     # phase 4a: hashed codes (wordkeys.hash_code)
            self.register_buffer('wk_kinds', torch.zeros(config.vocab_size, dtype=torch.long), persistent=True)
            self.register_buffer('wk_lex_hash', torch.zeros(int(config.mem_wk_tuples), dtype=torch.long), persistent=True)
            self.register_buffer('wk_lex_id', torch.zeros(int(config.mem_wk_tuples), dtype=torch.long), persistent=True)
        self.window = int(getattr(config, 'mem_window', 0))     # phase 4a: the causal window of the candidates (0: none)
        self.register_buffer('row_class', torch.zeros(self.slots, dtype=torch.int8), persistent=True)
        # mean candidates per position on the stand's training rows (index_build), for the FLOP count only
        self.register_buffer('n_cand_mean', torch.zeros(()), persistent=True)
        # I-att-max (docs/INDEX.md section 1.4): only maximal active entity n-grams are candidates; the form class of every row
        self.maximal = bool(getattr(config, 'mem_index_max', False))
        if self.maximal:
            self.register_buffer('row_entity', torch.zeros(self.slots, dtype=torch.bool), persistent=True)
        # I-att-max-rec (section 1.5): a learned bias on the logit of candidate i by the age t - t_i of its key (t_i -- where the
        # key became active), in buckets {0, 1, 2, 3-4, 5-8, 9-16, 17-32, 33+}; 8 scalars, init 0, the common lr
        self.recency = bool(getattr(config, 'mem_index_recency', False))
        if self.recency:
            assert self.read == 'att', 'the recency bias is a term of the softmax'
            self.rec_bias = nn.Parameter(torch.zeros(len(self.REC_EDGES) + 1))
            self.register_buffer('rec_edges', torch.tensor(self.REC_EDGES, dtype=torch.long), persistent=False)
        g = torch.Generator().manual_seed(config.mem_seed)
        # phase 4a (docs/PHASE4.md 1.3-1.4): rows init N(0, std^2) (std 0.02 there, 1 on bioS); behind the bus the table is not a
        # parameter of the module -- the rows of a micro-batch come in through `ext` (memory_bus.py)
        self.bus = bool(getattr(config, 'mem_bus', False))
        std = float(getattr(config, 'mem_init_std', 1.0))
        self.table = None if self.bus else nn.Parameter(torch.randn(self.slots, self.dv, generator=g) * std)
        self.ext = None        # phase 4a: (ev_local (B, E), ev_pos (B, E), rows (U, d_v)) -- events into the gathered rows
        self.grad_w = None     # phase 4b, arm M-std-al-w (owner 17.10): (B, T) weights of the gradient into the memory's output
        self.grad_w_at = 'out'  # 'out' -- α·W_o·e (arm -w, 17.10); 'e' -- the sum of rows only (arm -wm, owner 18.10)
        self.w_g = nn.Linear(self.dv, self.n_embd, bias=False)
        self.w_o = nn.Linear(self.dv, self.n_embd, bias=False)
        nn.init.normal_(self.w_g.weight, mean=0.0, std=0.02, generator=g)
        nn.init.zeros_(self.w_o.weight)
        if self.read == 'att':
            self.keys = nn.Parameter(torch.randn(self.slots, self.dv, generator=g))
            self.w_q = nn.Linear(self.n_embd, self.dv, bias=False)
            nn.init.normal_(self.w_q.weight, mean=0.0, std=0.02, generator=g)
        self.mem_param_count = sum(p.numel() for p in self.table_parameters())
        self.n_classes = 0
        self.remap = None
        self.trace = None
        self.trace_full = False      # evaluation only: the trace also carries w (B, T, E) and the candidate rows (B, E)
        self.split_nmax = 0          # arm M+G (owner 15.10): the first T·split_nmax events are R1, the rest G -- the trace carries both parts of e
        self.eval_scale = 1.0        # evaluation only (owner 15.10, diagnostic (д)): e (the sum of rows) times s before the gate and W_o
        self.diag = None             # owner 07.11 (analysis/p4_extra_updates.py, train_p4 diag_updates): a list -- (e with its retained grad, rows, mask) per forward

    def table_parameters(self):
        return ([] if self.table is None else [self.table]) + ([self.keys] if self.read == 'att' else [])

    def set_index(self, codes, row_class=None, n_cand_mean=None, row_entity=None, code_row=None):
        codes = torch.as_tensor(codes, dtype=torch.long)
        assert codes.numel() == self.n_codes, (codes.numel(), self.n_codes)
        if self.aliased:
            cr = torch.arange(self.n_codes) if code_row is None else torch.as_tensor(code_row, dtype=torch.long)
            assert cr.numel() == self.n_codes and int(cr.min()) >= 0 and int(cr.max()) < self.slots
            assert torch.equal(torch.unique(cr), torch.arange(self.slots)), 'every row needs at least one code'
            self.code_row.copy_(cr)
        else:
            assert code_row is None or torch.equal(torch.as_tensor(code_row), torch.arange(self.n_codes))
        assert bool((codes[1:] > codes[:-1]).all()), 'index codes must be sorted and unique'
        self.codes.copy_(codes)
        if row_class is not None:
            self.row_class.copy_(torch.as_tensor(row_class, dtype=torch.int8))
        if n_cand_mean is not None:
            self.n_cand_mean.fill_(float(n_cand_mean))
        if self.maximal:
            assert row_entity is not None, 'I-att-max needs the form class of every row'
            self.row_entity.copy_(torch.as_tensor(row_entity, dtype=torch.bool))

    def set_wordkeys(self, kinds, lex_hash, lex_id):
        """ step 6, rule r1: the token kinds and the lexicon (wordkeys.py) -- buffers, a checkpoint carries them """
        assert self.key_rule == 'r1'
        self.wk_kinds.copy_(torch.as_tensor(kinds, dtype=torch.long))
        self.wk_lex_hash.copy_(torch.as_tensor(lex_hash, dtype=torch.long))
        self.wk_lex_id.copy_(torch.as_tensor(lex_id, dtype=torch.long))

    def candidates(self, idx, events=None):
        """ rows (B, E), mask (B, T, E). Stage 1 of the retrieval: from the precomputed column when `events` is given
        (training: (ev_row, ev_pos) of the loader -- only a gather and a mask here), else computed from the tokens
        (textindex.candidates_torch; evaluation, where every document is whole inside the window). """
        if events is not None:
            assert not (self.maximal or self.recency or self.aliased), 'I-att-max(-rec), aliases, r1: stage 1 from the tokens only'
            rows, mask = self.candidates_from_events(idx, *events)
        else:
            from textindex import candidates_torch
            c = None
            if self.key_rule == 'r1':
                from wordkeys import ngram_codes
                c = ngram_codes(idx, self.wk_kinds, self.wk_lex_hash, self.wk_lex_id, self.wk_words, self.pad_id, self.nmax,
                                hashed=self.wk_hashed)
            rows, mask = candidates_torch(idx, self.codes, self.pad_id, self.vocab, self.nmax,
                                          row_entity=self.row_entity if self.maximal else None, c=c,
                                          code_row=self.code_row if self.aliased else None, window=self.window)
        if isinstance(self.remap, tuple):              # per batch row: src (B, K) -> dst (B, K), pad -2
            src, dst = (t.to(rows.device) for t in self.remap)
            hit = rows[:, :, None] == src[:, None, :]
            new = dst.gather(1, hit.to(torch.uint8).argmax(-1))
            rows = torch.where(hit.any(-1), new, rows)
        elif self.remap is not None:
            rows = torch.where(rows >= 0, self.remap.to(rows.device)[rows.clamp_min(0)], rows)
        return rows, mask

    def candidates_from_events(self, idx, ev_row, ev_pos, ev_end=None):
        """ events (B, E): row id (-1 padding) and activation position in the row (-1: activated earlier in the row's
        first document). Candidate of t: activated at or before t, in t's document. """
        x = idx.to(torch.long)
        T = x.shape[1]
        doc = (x == self.pad_id).long().cumsum(1)                                   # (B, T)
        pos = ev_pos.to(torch.long)
        ev_doc = torch.where(pos >= 0, doc.gather(1, pos.clamp_min(0)), torch.zeros_like(pos))
        t = torch.arange(T, device=x.device)
        rows = ev_row.to(torch.long)
        mask = ((rows >= 0)[:, None, :] & (pos[:, None, :] <= t[None, :, None])
                & (ev_doc[:, None, :] == doc[:, :, None]))
        if ev_end is not None:                         # phase 4a: the causal window (data/phase4/loader.Keys)
            mask = mask & (t[None, :, None] < ev_end.to(torch.long)[:, None, :])
        return rows, mask

    def read_weights(self, h, rows, mask):
        """ (B, T, E): 1 on every candidate (I-sum) or the softmax over the candidates (I-att) """
        if self.read == 'sum':
            return mask.to(h.dtype)
        k = F.embedding(rows.clamp_min(0), self.keys)                      # (B, E, d_v)
        q = self.w_q(rms_norm(h))                                          # (B, T, d_v)
        s = (q @ k.transpose(1, 2)) / math.sqrt(self.dv)
        if self.recency:
            s = s + self.recency_bias(mask.shape[1], mask.shape[2], s.device).to(s.dtype)
        s = s.masked_fill(~mask, float('-inf'))
        valid = mask.any(-1, keepdim=True)
        s = s.masked_fill(~valid, 0.0)               # a position with no candidate: no NaN, weights 0 below
        return torch.softmax(s.float(), dim=-1).to(h.dtype) * mask.to(h.dtype)

    def recency_bias(self, T, E, device):
        """ (T, E): b[bucket(t - t_i)] for the token path (event e ends at e // nmax); negative ages are masked anyway """
        t = torch.arange(T, device=device)[:, None]
        ti = (torch.arange(E, device=device) // self.nmax)[None, :]
        age = (t - ti).clamp_min(0)
        return self.rec_bias[torch.bucketize(age, self.rec_edges.to(device), right=True)]

    def forward(self, h, idx, it=0, events=None):
        if self.ext is not None:                       # phase 4a: the loader's events into the gathered rows of the micro-batch
            ev_local, ev_pos, ext_rows = self.ext[:3]
            rows, mask = self.candidates_from_events(idx, ev_local, ev_pos, self.ext[3] if len(self.ext) > 3 else None)
            if ext_rows.shape[0] == 0:                 # no key in the micro-batch: nothing is read
                ext_rows = ext_rows.new_zeros(1, ext_rows.shape[1])
            v = F.embedding(rows.clamp_min(0), ext_rows)
        else:
            rows, mask = self.candidates(idx, events)
            v = F.embedding(rows.clamp_min(0), self.table)                 # (B, E, d_v)
        w = self.read_weights(h, rows, mask)
        e = (w @ v.to(w.dtype)).to(h.dtype)                                # (B, T, d_v)
        if self.diag is not None:                      # owner 07.11: dL/de_t is the contribution of position t to every row read there (I-sum)
            if e.requires_grad:
                e.retain_grad()
            self.diag.append((e if e.requires_grad else None, rows, mask))
        if self.grad_w is not None and self.grad_w_at == 'e':  # arm M-std-al-wm (owner 18.10): only the gradient into the sum of rows
            e = _ScaleGrad.apply(e, self.grad_w[..., None].to(e.dtype))   # times w(t+1); the reader (W_o, gate, backbone) -- full
        if self.eval_scale != 1.0:
            e = e * self.eval_scale
        valid = mask.any(-1)
        g = (rms_norm(h) * rms_norm(self.w_g(e))).sum(-1, keepdim=True) / math.sqrt(self.n_embd)
        alpha = torch.sigmoid(g.abs().clamp_min(1e-6).sqrt() * g.sign())
        out = alpha * self.w_o(e) * valid[..., None].to(h.dtype)
        if self.grad_w is not None and self.grad_w_at == 'out':   # arm M-std-al-w: the gradient into m at t times w(t+1); forward unchanged
            out = _ScaleGrad.apply(out, self.grad_w[..., None].to(out.dtype))
        if self.trace is not None:
            tr = self._trace(it, h, e, w, rows, mask, valid, alpha, out)
            sp = int(self.split_nmax) * h.shape[1]
            if sp:                                     # e = e_R1 + e_G (I-sum is linear in the events): the two parts, one gate
                vv = v.to(w.dtype)
                tr['q_r1'] = (w[..., :sp] @ vv[:, :sp]).detach()
                tr['q_g'] = (w[..., sp:] @ vv[:, sp:]).detach()
            self.trace.append(tr)
        return h + out

    @torch.no_grad()
    def _trace(self, it, h, e, w, rows, mask, valid, alpha, out):
        nan = torch.full_like(alpha.squeeze(-1), float('nan'))
        ratio = out.norm(dim=-1) / h.norm(dim=-1).clamp_min(1e-12)
        wf = w.float()
        n_cand = mask.sum(-1).float()
        tr = {'it': it, 'q': e.detach(), 'valid': valid,
              'idx': rows.clamp_min(0).gather(1, wf.argmax(-1)).unsqueeze(-1),   # the heaviest row
              'alpha': torch.where(valid, alpha.squeeze(-1), nan),
              'contrib': torch.where(valid, ratio, nan),
              'n_cand': torch.where(valid, n_cand, nan)}
        if self.read == 'att':
            p = wf.clamp_min(1e-30)
            tr['entropy'] = torch.where(valid, -(wf * p.log()).sum(-1), nan)
        # the weight mass per class of the rows (generator classes, logs only); for I-sum the share
        # of candidates per class
        share = wf / wf.sum(-1, keepdim=True).clamp_min(1e-30)
        cls = self.row_class.long()[rows.clamp_min(0)]                         # (B, E)
        n_cls = int(self.row_class.max()) + 1 if self.slots else 1
        mass = torch.zeros(*share.shape[:2], max(n_cls, 1), device=share.device)
        mass.scatter_add_(2, cls[:, None, :].expand_as(share), share)
        tr['mass'] = mass
        if self.trace_full:
            tr['w'], tr['rows'] = wf, rows
        for k in range(mass.shape[-1]):                     # per class, as (B, T) fields for the logs
            tr[f'mass_c{k}'] = torch.where(valid, mass[..., k], nan)
        return tr

    def flops_per_token(self, n_cand=None):
        """ W_g and W_o (6·in·out each, flops.py), plus the read over the candidates: for I-att W_q, the
        scores and the weighted sum (2·n_cand·d_v each, ×3 for the backward), for I-sum the sum. n_cand --
        the mean number of candidates per position; None takes the stand's (n_cand_mean, 0 if unknown).
        Analytic: the implementation computes the read over all 3T events of a row under a mask. """
        if n_cand is None:
            n_cand = float(self.n_cand_mean)
        f = 2 * 6 * self.dv * self.n_embd
        if self.read == 'att':
            f += 6 * self.n_embd * self.dv
        if n_cand:
            f += 3 * 2 * n_cand * self.dv * (2 if self.read == 'att' else 1)
        return f

    def extra_repr(self):
        return (f"rows={self.slots} (admitted keys), d_v={self.dv}, read={self.read}, "
                f"params={self.mem_param_count:,}")


def accumulation_freeze(model, old_pos):
    """ Step 5 (docs/INDEX.md section 5): only the memory's table parameters (V and, for I-att, the keys) keep
    requires_grad; -> (rows,) bool mask, True on the OLD rows (`old_pos`: old row -> grown row), whose gradient the
    training loop zeroes. """
    mem = model.memory
    assert isinstance(mem, IndexMemory), 'accumulation is defined for the index memory'
    for p in model.parameters():
        p.requires_grad_(False)
    for p in mem.table_parameters():
        p.requires_grad_(True)
    frozen = torch.zeros(mem.slots, dtype=torch.bool)
    frozen[torch.as_tensor(old_pos, dtype=torch.long)] = True
    return frozen


@torch.no_grad()
def accumulation_init(model, base_state, old_pos):
    """ Step 5: the weights of the base run into a model whose index memory is the GROWN index (set_index done).
    Every tensor but the rows comes over as is; the old rows go to their grown ids (`old_pos`), the new rows keep their
    fresh N(0, 1) init (mem_seed of the new run). -> the frozen-row mask of accumulation_freeze. """
    mem = model.memory
    base_state = {k[len('_orig_mod.'):] if k.startswith('_orig_mod.') else k: v for k, v in base_state.items()}
    old_pos = torch.as_tensor(old_pos, dtype=torch.long)
    rows = {'memory.table'} | ({'memory.keys'} if mem.read == 'att' else set())
    index_bufs = {'memory.codes', 'memory.row_class', 'memory.n_cand_mean'}
    assert bool((mem.codes[old_pos] == base_state['memory.codes']).all()), 'old_pos does not map the base index'
    rest = {k: v for k, v in base_state.items() if k not in rows | index_bufs}
    missing, unexpected = model.load_state_dict(rest, strict=False)
    assert not unexpected and set(missing) == rows | index_bufs, (missing, unexpected)
    for name in rows:
        p = dict(model.named_parameters())[name]
        assert base_state[name].shape[0] == len(old_pos)
        p[old_pos] = base_state[name].to(p.dtype)
    return accumulation_freeze(model, old_pos)


def make_memory(config):
    """ 'hash': Engram-lite (phases 1-3, the revision); 'latent': step 3 (M1, M2);
    'fixedkey': step 3, arm M4; 'person': phase 3.5, arms C and C′; 'index': step 4, I-sum and I-att. """
    kind = getattr(config, 'mem_kind', 'hash')
    assert kind in ('hash', 'latent', 'fixedkey', 'person', 'index'), kind
    if kind == 'index':
        return IndexMemory(config)
    if kind == 'latent':
        return LatentMemory(config)
    if kind == 'person':
        return PersonMemory(config)
    return FixedKeyMemory(config) if kind == 'fixedkey' else HashedMemory(config)


def memory_layers(config):
    """ Which block outputs the memory is attached to: [2] by default, [2, L//2] deep
    (docs/DESIGN.md section 3).  Indices are 1-based block numbers, as in the spec.

    The invariant is not cosmetic. A row is retrieved at the position of the *address* --
    the last token of the name -- while the attribute values are generated further along
    the text, and only attention in the blocks that come *after* the memory can carry the
    retrieved row there. Attach it after the last block and the table is alive in the
    gradient but dead in the bits: it could only help predict the token immediately after
    the name. So at least one block must follow.
    """
    if config.mem_layers:
        layers = tuple(config.mem_layers)
    else:
        layers = (2, config.n_layer // 2) if config.n_layer >= 8 else (2,)
    # The latent memory of step 3 reads at the position where the answer is predicted, so its
    # output is useful after the last block too: arm M2 reads after the shared stack on every
    # pass (docs/STEP3.md section 2).
    last = config.n_layer if getattr(config, 'mem_kind', 'hash') != 'hash' else config.n_layer - 1
    # Block number 0 -- before the first block of the pass `mem_pass` (phase 3.5, arm C′: the
    # injection before the third pass). Blocks follow it by construction, but only on a pass
    # that exists; otherwise the memory would silently never be read.
    first = 1
    if getattr(config, 'mem_pass', 0):
        assert config.mem_pass < getattr(config, 'loop_iters', 1), \
            f"mem_pass={config.mem_pass} with loop_iters={config.loop_iters}: never read"
        first = 0
    for i in layers:
        if not first <= i <= last:
            raise ValueError(
                f"memory attached after block {i} of {config.n_layer}: at least one block "
                f"must follow the memory, or the retrieved row can never reach the positions "
                f"where the values are generated and the table will read as empty when it is "
                f"only undeliverable (memory.py: memory_layers)")
    return layers

def memory_grad_norm(model):
    """ Gradient norm of the tables alone -- logged separately, because the tables get a
    different learning rate and their gradients are extremely sparse. """
    mem = getattr(model, 'memory', None)
    if mem is None:
        return -1.0
    total = 0.0
    for p in mem.table_parameters():
        if p.grad is not None:
            total += float(p.grad.detach().norm(2)) ** 2
    return math.sqrt(total)
