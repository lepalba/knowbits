"""
Phase 4a, the PHASE4 notes (not in this repository) sections 1.1-1.4: the loader of a mixed stream (data/phase4/mix.py) -- one epoch, every document once.

    rows      the stream cut into consecutive rows of block_size tokens (X) with the next tokens as targets (Y); micro-batch k =
              rows [k·B, (k+1)·B)
    events    the candidates of the memory are known HERE, before the forward (section 1.4): the R1 keys of the micro-batch
              (wordkeys.ngram_codes, hashed) -> admitted codes -> rows; per batch row only the FIRST occurrence of a table row in a
              document is an event (the candidates are a set of rows, as textindex.candidates_torch); an event is (row, activation
              position); IndexMemory.candidates_from_events turns events into the causal mask on the card
    unique    the unique rows of the micro-batch (what the bus gathers) and the events re-indexed into them (ev_local)
"""

from __future__ import annotations

import os

import numpy as np
import torch

import wordkeys as wk


class Keys:
    """ the key function and the admitted codes of an index (data/phase4/index.py), on the CPU """

    def __init__(self, mix_dir, index='index_r1.npz', window=0, alias=''):
        z = np.load(os.path.join(mix_dir, index))
        lex = wk.Lexicon.load(os.path.join(mix_dir, 'index_r1_lex.npz'))
        self.codes = torch.as_tensor(z['codes'], dtype=torch.long)
        self.shape = torch.as_tensor(z['shape'], dtype=torch.long) if 'shape' in z.files else None
        self.kinds = torch.as_tensor(z['kinds'], dtype=torch.long)
        self.lex_hash, self.lex_id = lex.tensors()
        self.W = len(lex)
        self.n_rows = len(self.codes)
        self.n_tuples = len(lex.tuple_hash)
        self.nmax = wk.NMAX
        self.window = int(window)
        # phase 4b, arm M-std-al (the PHASE4B notes (not in this repository) 1.4): the oracle alias table -- every row of an unambiguous name form of an entity is
        # read as the entity's one canonical row (index_alias.npz: remap, n_rows); '' -- identity (M-std)
        self.remap = None
        if alias:
            self.remap = torch.as_tensor(np.load(os.path.join(mix_dir, alias))['remap'], dtype=torch.long)
            assert len(self.remap) == self.n_rows, 'the alias table belongs to another index'

    def install(self, entries):
        """ evaluation only (phase 4b, R3 on queries): extra lexicon entries {token-tuple hash: word id}; existing hashes are kept """
        d = dict(zip(self.lex_hash.tolist(), self.lex_id.tolist()))
        for h, i in entries.items():
            d.setdefault(int(h), int(i))
        ks = sorted(d)
        self.lex_hash = torch.tensor(ks, dtype=torch.long)
        self.lex_id = torch.tensor([d[k] for k in ks], dtype=torch.long)

    def entity_cover(self, x, eot=0):
        """ phase 4b, arm M-std-al-w (owner 17.10): (B, T) bool -- the token lies inside an occurrence of an ADMITTED key of the
        ENTITY shape (any n; the words of the n-gram, first token of its first word .. last token of its last word) """
        SHAPE_ENTITY = 0                                   # data/phase4/index.SHAPE_ENTITY
        B, T = x.shape
        c, slots, _ = wk.ngram_codes(x, self.kinds, self.lex_hash, self.lex_id, self.W, eot, self.nmax, hashed=True, return_slots=True)
        at = torch.searchsorted(self.codes, c.clamp_min(0)).clamp_max(self.n_rows - 1)
        ok = (c >= 0) & (self.codes[at] == c) & (slots >= 0)
        if self.shape is not None:
            ok &= self.shape[at] == SHAPE_ENTITY
        w = wk.words(x.to(torch.long), self.kinds)
        diff = torch.zeros(B, T + 1, dtype=torch.long)
        for n in range(1, self.nmax + 1):
            m = ok[..., n - 1]
            last = slots[..., n - 1].clamp_min(0)
            first = (last - (n - 1)).clamp_min(0)
            s = torch.where(m, w['w_start'].gather(1, first), torch.full_like(last, T))
            e = torch.where(m, w['w_end'].gather(1, last) + 1, torch.full_like(last, T))
            diff.scatter_add_(1, s, m.long())
            diff.scatter_add_(1, e, -m.long())
        return diff.cumsum(1)[:, :T] > 0

    def events(self, x, eot=0):
        """ x (B, T) long -> ev_row (B, E), ev_pos (B, E), ev_end (B, E) or None: E = T·nmax; -1 where no event. Without a window:
        the first occurrence of a row per document, active to the document's end (ev_end None); with the window W (owner 11.10):
        every occurrence, active on [pos, min(pos + W, next occurrence of the row in the document)) -- textindex.window_ends """
        B, T = x.shape
        c = wk.ngram_codes(x, self.kinds, self.lex_hash, self.lex_id, self.W, eot, self.nmax, hashed=True)    # (B, T, nmax)
        c = c.reshape(B, -1)
        at = torch.searchsorted(self.codes, c.clamp_min(0)).clamp_max(self.n_rows - 1)
        rows = torch.where((c >= 0) & (self.codes[at] == c), at, torch.full_like(at, -1))
        if self.remap is not None:
            rows = torch.where(rows >= 0, self.remap[rows.clamp_min(0)], rows)
        pos = torch.arange(T * self.nmax).expand(B, -1) // self.nmax
        doc = (x == eot).long().cumsum(1)
        ev_doc = doc.gather(1, pos)
        # first occurrence of (document, row) per batch row: sort by (document, row, position), keep the group heads
        key = (ev_doc * (self.n_rows + 1) + (rows + 1)) * (T * self.nmax) + torch.arange(T * self.nmax)
        skey, order = key.sort(1)
        grp = skey // (T * self.nmax)
        head = torch.ones_like(grp, dtype=torch.bool)
        head[:, 1:] = grp[:, 1:] != grp[:, :-1]
        first = torch.zeros_like(head).scatter(1, order, head)
        if self.window:
            from textindex import window_ends
            ok = rows >= 0
            ends = window_ends(torch.where(ok, rows, -1), torch.where(ok, pos, -1), ev_doc, self.window)
            return torch.where(ok, rows, -1), torch.where(ok, pos, -1), ends
        ok = (rows >= 0) & first
        return torch.where(ok, rows, -1), torch.where(ok, pos, -1), None


def localize(ev_row):
    """ -> unique rows (U,), ev_local (B, E) indices into them (-1 kept) """
    valid = ev_row >= 0
    u, inv = torch.unique(ev_row[valid], return_inverse=True)
    loc = torch.full_like(ev_row, -1)
    loc[valid] = inv
    return u, loc


class Stream:
    """ consecutive rows of the training stream; micro-batch k """

    def __init__(self, mix_dir, block_size, batch_rows, split='train'):
        self.mm = np.memmap(os.path.join(mix_dir, f'{split}.bin'), dtype=np.uint16, mode='r')
        self.T, self.B = block_size, batch_rows
        self.n_rows = (len(self.mm) - 1) // block_size
        self.n_micro = self.n_rows // batch_rows

    def micro(self, k):
        r0 = k * self.B
        a = np.asarray(self.mm[r0 * self.T:(r0 + self.B) * self.T + 1], dtype=np.int64)
        x = torch.as_tensor(a[:-1].reshape(self.B, self.T))
        y = torch.as_tensor(np.asarray(self.mm[r0 * self.T + 1:(r0 + self.B) * self.T + 1], dtype=np.int64).reshape(self.B, self.T))
        return x, y
