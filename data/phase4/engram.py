"""
Phase 4a, arm G (owner, the project log, 13.10): keys R0 in the Engram form -- the BPE n-grams (n = 1..3) ENDING at the current token, hashed into a
table of the same size as M's (5 083 630 rows), no admission. The candidates of position t are exactly its own n-grams (≈ 3 rows): the key is
active at the n-gram's last token only; unigrams included; an n-gram never crosses a document boundary (no EOT inside it).

The interface is that of data/phase4/loader.Keys, so train_p4, the bus and the module are unchanged: events(x) -> ev_row (B, T·nmax) with
the event of (t, n) at t·nmax + n − 1, ev_pos = t, ev_end = t + 1 (the window of the module: active on [pos, end)).

The hash: splitmix64 over (n, token ids), int64 with wrap-around, the row = hash mod n_rows (deterministic, seeded; collisions are part of
the arm, as in Engram).
"""

from __future__ import annotations

import torch

NMAX = 3


def _s64(c):
    return c - (1 << 64) if c >= (1 << 63) else c


_GOLD = _s64(0x9E3779B97F4A7C15)
_C1 = _s64(0xBF58476D1CE4E5B9)
_C2 = _s64(0x94D049BB133111EB)


def _mix(z):
    z = (z ^ (z >> 30)) * _C1
    z = (z ^ (z >> 27)) * _C2
    return z ^ (z >> 31)


class EngramKeys:
    def __init__(self, n_rows, seed=0, eot=0, offset=0):
        self.n_rows = int(n_rows)
        self.offset = int(offset)              # arm M+G: G's rows after R1's in one table of the bus
        self.nmax = NMAX
        self.seed = int(seed)
        self.eot = int(eot)

    def rows_of(self, x):
        """ x (B, T) long -> (B, T, nmax): the row of the n-gram ending at t, -1 where it does not exist (start of the row, EOT inside) """
        x = x.to(torch.long)
        B, T = x.shape
        out = torch.full((B, T, NMAX), -1, dtype=torch.long)
        ok = torch.ones(B, T, dtype=torch.bool)
        h = torch.full((B, T), self.seed, dtype=torch.long)
        for n in range(1, NMAX + 1):
            j = n - 1                                                   # the token t - j joins the n-gram
            tok = torch.full_like(x, self.eot)
            tok[:, j:] = x[:, :T - j]
            ok = ok & (tok != self.eot)
            if j:
                ok[:, :j] = False
            h = _mix(h + _GOLD * (tok + 1))
            code = _mix(h ^ n)
            out[:, :, n - 1] = torch.where(ok, torch.remainder(code, self.n_rows) + self.offset, torch.full_like(code, -1))
        return out

    def codes_of(self, x):
        """ owner 05.11 (the load of G's rows, analysis/g_load.py): the 64-bit codes of the n-grams before the mod, as rows_of --
        (codes (B, T, nmax) int64, ok (B, T, nmax) bool); rows_of == remainder(codes, n_rows) + offset where ok """
        x = x.to(torch.long)
        B, T = x.shape
        codes = torch.zeros(B, T, NMAX, dtype=torch.long)
        oks = torch.zeros(B, T, NMAX, dtype=torch.bool)
        ok = torch.ones(B, T, dtype=torch.bool)
        h = torch.full((B, T), self.seed, dtype=torch.long)
        for n in range(1, NMAX + 1):
            j = n - 1
            tok = torch.full_like(x, self.eot)
            tok[:, j:] = x[:, :T - j]
            ok = ok & (tok != self.eot)
            if j:
                ok[:, :j] = False
            h = _mix(h + _GOLD * (tok + 1))
            codes[:, :, n - 1] = _mix(h ^ n)
            oks[:, :, n - 1] = ok
        return codes, oks

    def events(self, x, eot=None):
        B, T = x.shape
        rows = self.rows_of(x).reshape(B, T * NMAX)
        pos = (torch.arange(T * NMAX) // NMAX).expand(B, -1)
        ok = rows >= 0
        ev_pos = torch.where(ok, pos, torch.full_like(pos, -1))
        return rows, ev_pos, torch.where(ok, pos + 1, torch.full_like(pos, -1))


class CombinedKeys:
    """ arm M+G (owner 15.10): the R1 index keys (data/phase4/loader.Keys, window) and the Engram keys G in ONE list of events per row --
    R1's events first (T·nmax_R1), then G's (T·NMAX) with rows shifted by R1's table size; one table of the bus with both, one gate. """

    def __init__(self, r1, g):
        assert g.offset == r1.n_rows, 'G rows must follow the R1 rows'
        self.r1, self.g = r1, g
        self.n_rows = r1.n_rows + g.n_rows
        self.nmax = r1.nmax + g.nmax

    def split(self, T):
        return T * self.r1.nmax

    def events(self, x, eot=0):
        ra, pa, ea = self.r1.events(x)
        rb, pb, eb = self.g.events(x)
        if ea is None:                                  # R1 without a window: active to the document's end
            ea = torch.full_like(pa, x.shape[1])
        return torch.cat([ra, rb], 1), torch.cat([pa, pb], 1), torch.cat([ea, eb], 1)
