"""
Step 6 (the KEYS notes (not in this repository) section 1, rule R1; the BIOS_RU notes (not in this repository) section 1.4): keys are n-grams (n <= 3) of WORDS of the normalized
string, not of BPE tokens. Everything here is deterministic and computed from the tokens before the read; the memory
(memory.py, IndexMemory with mem_key_rule='r1') only reads what this module decides.

    BPE tokens -> words      a word is a run of letter/digit tokens: it starts at a token with a leading space (or at a letter/
                             digit token after a non-word token) and continues over tokens without a leading space; a lone
                             '-', "'", '’' or '.' between two letter/digit tokens of one word is a joiner (removed by the
                             normalization). Punctuation and EOT are not words; words are separated by spaces and punctuation.
    word -> normalized       NFKC, lower case, ё -> е, joiners removed (`normalize`)
    word -> word id          through a LEXICON built from the stand's corpus: a 62-bit hash of the word's token-id tuple
                             (two polynomial hashes mod primes < 2^31, no integer overflow anywhere) -> the id of its
                             normalized string; several token tuples (case variants) map to one id. A tuple the lexicon has
                             not seen has no id and makes no key.
    n-gram -> code           exact packing of the word ids, ((w1·W + w2)·W + w3)·4 + n over a lexicon of W words, inside one
                             segment between punctuation tokens (the KEYS notes (not in this repository): words are bounded by spaces AND punctuation; the
                             executor reads punctuation as a bound of the n-gram too -- 'Smith: 1974. Lee' gives no key
                             'smith 1974'), hence inside one document; term_id = xxhash64 of the
                             normalized n-gram string (`xxh64`, seed 0) is kept next to every admitted code for the record --
                             the spec's global key; the runtime looks up the exact code, which is equivalent and collision-free.
    activation               at the token AFTER the last token of the n-gram's last word (the KEYS notes (not in this repository) says "on the last BPE token
                             of the last word"; at that token the model cannot yet know that the word has ended -- the next
                             token could continue it -- so activating there would leak the next token; the first token that
                             shows the end is the next one), or two tokens after when the next token is a joiner candidate
                             (whether it joins is decided by the token after it). A word whose end is followed by EOT or by the end of the window is
                             never active; a word cut by the start of the window (a continuation token at position 0) is
                             invalid.

One implementation, in torch, serves training and evaluation (a (B, T) batch, on its device, inside the memory) and the corpus
pass (a flat stream as a (1, L) batch on CPU, for df and the lexicon) -- the two cannot disagree.
"""

from __future__ import annotations

import struct
import unicodedata

import numpy as np
import torch

NMAX = 3
LEN_BITS = 2
P1, P2 = 2147483629, 2147483587           # primes < 2^31
B1, B2 = 1000003, 1000033
LMAX = 32                                  # tokens per word at most (longer words are invalid)
JOINERS = ('-', "'", '’', '.')

PUNCT, START, CONT, JOIN, SPECIAL, SPACE = 0, 1, 2, 3, 4, 5


# ---------------------------------------------------------------- xxhash64 (the spec's term_id), pure python

_M64 = (1 << 64) - 1
_X1, _X2, _X3, _X4, _X5 = (11400714785074694791, 14029467366897019727, 1609587929392839161,
                           9650029242287828579, 2870177450012600261)


def _rotl(x, r):
    return ((x << r) | (x >> (64 - r))) & _M64


def _round(acc, lane):
    acc = (acc + lane * _X2) & _M64
    return (_rotl(acc, 31) * _X1) & _M64


def _merge(acc, val):
    acc ^= _round(0, val)
    return (acc * _X1 + _X4) & _M64


def xxh64(data: bytes, seed: int = 0) -> int:
    n, p = len(data), 0
    if n >= 32:
        v = [(seed + _X1 + _X2) & _M64, (seed + _X2) & _M64, seed & _M64, (seed - _X1) & _M64]
        while p + 32 <= n:
            for k in range(4):
                v[k] = _round(v[k], struct.unpack_from('<Q', data, p + 8 * k)[0])
            p += 32
        h = (_rotl(v[0], 1) + _rotl(v[1], 7) + _rotl(v[2], 12) + _rotl(v[3], 18)) & _M64
        for k in range(4):
            h = _merge(h, v[k])
    else:
        h = (seed + _X5) & _M64
    h = (h + n) & _M64
    while p + 8 <= n:
        h ^= _round(0, struct.unpack_from('<Q', data, p)[0])
        h = (_rotl(h, 27) * _X1 + _X4) & _M64
        p += 8
    if p + 4 <= n:
        h ^= (struct.unpack_from('<I', data, p)[0] * _X1) & _M64
        h = (_rotl(h, 23) * _X2 + _X3) & _M64
        p += 4
    while p < n:
        h ^= (data[p] * _X5) & _M64
        h = (_rotl(h, 11) * _X1) & _M64
        p += 1
    h ^= h >> 33
    h = (h * _X2) & _M64
    h ^= h >> 29
    h = (h * _X3) & _M64
    h ^= h >> 32
    return h


def term_id(ngram_string: str) -> int:
    return xxh64(ngram_string.encode('utf-8'), 0)


# ---------------------------------------------------------------- normalization and token kinds

def normalize(word: str) -> str:
    """ NFKC, lower case, ё -> е, joiners inside the word removed (the KEYS notes (not in this repository) R1) """
    s = unicodedata.normalize('NFKC', word).strip().lower().replace('ё', 'е')
    return ''.join(ch for ch in s if ch not in JOINERS)


def token_kinds(vocab_strings, specials=()):
    """ int8 per token id: START (leading space + letter/digit), CONT (letter/digit, no leading space), JOIN (exactly one of
    JOINERS), SPECIAL, SPACE (whitespace only), PUNCT (everything else) """
    out = np.zeros(len(vocab_strings), dtype=np.int8)
    for i, s in enumerate(vocab_strings):
        if s in specials:
            out[i] = SPECIAL
        elif s.startswith(' ') and s[1:2].isalnum():
            out[i] = START
        elif s[:1].isalnum():
            out[i] = CONT
        elif s in JOINERS:
            out[i] = JOIN
        elif not s.strip():
            out[i] = SPACE
        else:
            out[i] = PUNCT
    return out


def _pow_table(device):
    p1, p2 = [1], [1]
    for _ in range(LMAX):
        p1.append(p1[-1] * B1 % P1)
        p2.append(p2[-1] * B2 % P2)
    return torch.tensor(p1, dtype=torch.long, device=device), torch.tensor(p2, dtype=torch.long, device=device)


def _shift(x, k, fill):
    """ x shifted along dim 1 by k (k > 0: x[t-k] at t; k < 0: x[t+|k|] at t), padded with `fill` """
    out = torch.full_like(x, fill)
    if k > 0:
        out[:, k:] = x[:, :-k]
    else:
        out[:, :k] = x[:, -k:]
    return out


def words(idx, kinds):
    """ Words of a (B, T) batch. -> dict of (B, T) tensors:
         start  bool  a word starts here;   wid  long  row-local word number of the token (-1: not in a word)
         per word slot j (row-local order, (B, T), -1 / False where no word j):
         w_start, w_end (first and last token), w_hash (62-bit token-tuple hash), w_valid """
    x = idx.to(torch.long)
    B, T = x.shape
    k = kinds[x]
    alnum = (k == START) | (k == CONT)
    join = (k == JOIN) & _shift(alnum, 1, False) & _shift(k == CONT, -1, False)
    in_word = alnum | join
    start = in_word & ((k == START) | ~_shift(in_word, 1, False))
    wid = torch.where(in_word, start.long().cumsum(1) - 1, torch.full_like(x, -1))
    pos = torch.arange(T, device=x.device).expand(B, T)
    slot = wid.clamp_min(0)
    big = torch.full((B, T), T, dtype=torch.long, device=x.device)
    w_start = big.scatter_reduce(1, slot, torch.where(in_word, pos, big), 'amin', include_self=True)
    w_end = torch.full((B, T), -1, dtype=torch.long, device=x.device).scatter_reduce(
        1, slot, torch.where(in_word, pos, torch.full_like(pos, -1)), 'amax', include_self=True)
    n_words = start.sum(1, keepdim=True)
    has = torch.arange(T, device=x.device)[None, :] < n_words
    length = (w_end - w_start + 1).clamp_min(0)
    # the tuple hash: sum over the word's tokens of (id + 1)·B^(L-1-k) mod P, two primes
    p1, p2 = _pow_table(x.device)
    L_tok = length.gather(1, slot)
    k_tok = pos - w_start.gather(1, slot)
    e = (L_tok - 1 - k_tok).clamp(0, LMAX)
    v = x + 1
    c1 = torch.where(in_word, (v * p1[e]) % P1, torch.zeros_like(x))
    c2 = torch.where(in_word, (v * p2[e]) % P2, torch.zeros_like(x))
    h1 = torch.zeros((B, T), dtype=torch.long, device=x.device).scatter_add(1, slot, c1) % P1
    h2 = torch.zeros((B, T), dtype=torch.long, device=x.device).scatter_add(1, slot, c2) % P2
    w_hash = (h1 << 31) | h2
    # a word cut by the start of the row (a continuation at position 0) or longer than LMAX tokens is invalid
    cut = (w_start == 0) & (k[:, :1] == CONT)
    w_valid = has & ~cut & (length <= LMAX)
    # a punctuation token (or EOT, or a joiner candidate that did not join) bounds the n-grams: words of one n-gram lie in
    # one segment
    boundary = ~in_word & (k != SPACE)
    seg = boundary.long().cumsum(1)
    w_seg = torch.where(has, seg.gather(1, w_start.clamp(0, T - 1)), torch.full_like(x, -1))
    return {'start': start, 'wid': wid, 'w_start': torch.where(has, w_start, -1), 'w_end': torch.where(has, w_end, -1),
            'w_hash': torch.where(has, w_hash, -1), 'w_valid': w_valid, 'w_seg': w_seg}


def word_ids(w, lex_hash, lex_id):
    """ (B, T) lexicon id of each word slot, -1 where the word is invalid or not in the lexicon """
    h = w['w_hash']
    if len(lex_hash) == 0:
        return torch.full_like(h, -1)
    at = torch.searchsorted(lex_hash, h.clamp_min(0)).clamp_max(len(lex_hash) - 1)
    hit = w['w_valid'] & (lex_hash[at] == h)
    return torch.where(hit, lex_id[at].long(), torch.full_like(h, -1))


# phase 4a (owner, 11.10): with a lexicon of millions of words the packed code overflows int64; the HASHED code is a 60-bit mix
# of the word ids (wrapping int64 arithmetic, the same on every device), the length n in the low LEN_BITS bits
HASH_MUL1 = 0x9E3779B97F4A7C15 - (1 << 64)
HASH_MUL2 = 0xBF58476D1CE4E5B9 - (1 << 64)
HASH_BITS = 60


def hash_code(ids_seq, n):
    """ the hashed code of a word n-gram: ids_seq -- tensors (or ints) of the word ids, first to last """
    h = None
    for i in ids_seq:
        i = torch.as_tensor(i, dtype=torch.long)
        h = (i + 1) if h is None else h * HASH_MUL1 + (i + 1)
    h = h ^ (h >> 31)
    h = h * HASH_MUL2
    h = h ^ (h >> 29)
    return ((h & ((1 << HASH_BITS) - 1)) << LEN_BITS) | n


def ngram_codes(idx, kinds, lex_hash, lex_id, lex_size, eot, nmax=NMAX, hashed=False, return_slots=False):
    """ (B, T, nmax): at position t, column n-1 holds the code of the word n-gram that ACTIVATES at t (its last word ended at
    t-1 and token t is not EOT), -1 elsewhere. A word n-gram lies inside one document and has every word in the lexicon.
    `hashed` -- the hashed code (phase 4a); `return_slots` -- also (B, T, nmax) the slot of the n-gram's last word (-1: none) and
    the (B, T) word ids per slot. """
    x = idx.to(torch.long)
    B, T = x.shape
    W = int(lex_size)
    assert hashed or (W ** nmax) << LEN_BITS < 1 << 62, f'lexicon of {W} words: codes would overflow'
    w = words(x, kinds)
    ids = word_ids(w, lex_hash, lex_id)                                    # (B, T) per word slot
    doc = (x == eot).long().cumsum(1)
    wdoc = w['w_seg']          # the segment (between punctuation tokens) -- inside one document by construction
    # the end of a word is visible at the next token -- unless that token is a joiner candidate, whose role (inside the word
    # or after it) is decided by the token after it; then the end is visible one token later
    nxt = w['w_end'] + 1
    after_join = kinds[x.gather(1, nxt.clamp(0, T - 1))] == JOIN
    act = torch.where(after_join, nxt + 1, nxt)
    ok_act = (w['w_end'] >= 0) & (act < T)
    ok_act = ok_act & (x.gather(1, act.clamp(0, T - 1)) != eot)
    out = torch.full((B, T, nmax), -1, dtype=torch.long, device=x.device)
    slots = torch.full((B, T, nmax), -1, dtype=torch.long, device=x.device) if return_slots else None
    jslot = torch.arange(T, device=x.device).expand(B, T)
    good = ok_act.clone()
    for n in range(1, nmax + 1):
        m = n - 1                                   # the first word of the n-gram is word slot j - m
        first_id = _shift(ids, m, -1) if m else ids
        first_doc = _shift(wdoc, m, -2) if m else wdoc
        good = good & (first_id >= 0) & (first_doc == wdoc)
        seq = [(_shift(ids, r, -1) if r else ids).clamp_min(0) for r in range(m, -1, -1)]      # w_{j-m}, ..., w_j
        if hashed:
            full = hash_code(seq, n)
        else:
            code = torch.zeros_like(x)
            for v in seq:
                code = code * W + v
            full = (code << LEN_BITS) | n
        c = torch.where(good, full, torch.full_like(x, -1))
        tgt = torch.where(good, act, torch.full_like(act, T))                  # T: dropped
        buf = torch.full((B, T + 1), -1, dtype=torch.long, device=x.device)
        buf.scatter_(1, tgt, c)
        out[:, :, n - 1] = buf[:, :T]
        if return_slots:
            sb = torch.full((B, T + 1), -1, dtype=torch.long, device=x.device)
            sb.scatter_(1, tgt, torch.where(good, jslot, torch.full_like(x, -1)))
            slots[:, :, n - 1] = sb[:, :T]
    if return_slots:
        return out, slots, ids
    return out


def unpack(code, W):
    n = int(code) & ((1 << LEN_BITS) - 1)
    c = int(code) >> LEN_BITS
    out = []
    for _ in range(n):
        out.append(c % W)
        c //= W
    return tuple(reversed(out))


def pack(word_id_tuple, W):
    c = 0
    for i in word_id_tuple:
        c = c * W + int(i)
    return (c << LEN_BITS) | len(word_id_tuple)


# ---------------------------------------------------------------- lexicon (corpus pass)

class Lexicon:
    """ token-tuple hash -> word id; id -> normalized string; built from token streams """

    def __init__(self, tuple_hash, tuple_word, strings):
        order = np.argsort(tuple_hash)
        self.tuple_hash = np.asarray(tuple_hash, dtype=np.int64)[order]
        self.tuple_word = np.asarray(tuple_word, dtype=np.int32)[order]
        assert np.all(self.tuple_hash[1:] > self.tuple_hash[:-1]), 'tuple hashes collide'
        self.strings = list(strings)

    def __len__(self):
        return len(self.strings)

    @classmethod
    def build(cls, streams, kinds, decode):
        """ streams: iterable of 1-D token arrays; decode(list of ids) -> surface string of a word """
        kinds_t = torch.as_tensor(kinds)
        examples = {}
        for s in streams:
            x = torch.as_tensor(np.asarray(s, dtype=np.int64))[None, :]
            w = words(x, kinds_t)
            sel = w['w_valid'][0]
            hs = w['w_hash'][0][sel].tolist()
            st, en = w['w_start'][0][sel].tolist(), w['w_end'][0][sel].tolist()
            for h, a, b in zip(hs, st, en):
                if h not in examples:
                    examples[h] = x[0, a:b + 1].tolist()
        norm = {h: normalize(decode(ids)) for h, ids in examples.items()}
        strings = sorted(set(norm.values()))
        sid = {s: i for i, s in enumerate(strings)}
        hs = sorted(norm)
        return cls(hs, [sid[norm[h]] for h in hs], strings)

    def tensors(self, device=None):
        return (torch.as_tensor(self.tuple_hash, device=device), torch.as_tensor(self.tuple_word, device=device))

    def ngram_string(self, code):
        return ' '.join(self.strings[i] for i in unpack(code, len(self)))

    def save(self, path, **extra):
        np.savez(path, tuple_hash=self.tuple_hash, tuple_word=self.tuple_word,
                 strings=np.array(self.strings, dtype=object), **extra)

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=True)
        return cls(z['tuple_hash'], z['tuple_word'], z['strings'].tolist())


def stream_codes(tokens, kinds, lex, eot, nmax=NMAX):
    """ the corpus pass: (activation positions, codes (N, nmax)) of a flat stream (a (1, L) batch on CPU) """
    x = torch.as_tensor(np.asarray(tokens, dtype=np.int64))[None, :]
    lh, lw = lex.tensors()
    c = ngram_codes(x, torch.as_tensor(kinds), lh, lw, len(lex), eot, nmax)[0]       # (L, nmax)
    pos = torch.nonzero((c >= 0).any(1)).flatten()
    return pos.numpy(), c[pos].numpy()


def doc_unique_codes(tokens, kinds, lex, eot, nmax=NMAX):
    """ one entry per (document, key) of a flat stream of documents: what df counts """
    pos, c = stream_codes(tokens, kinds, lex, eot, nmax)
    doc = np.cumsum(np.asarray(tokens) == eot)[pos]
    doc = np.repeat(doc, nmax)
    flat = c.reshape(-1)
    keep = flat >= 0
    flat, doc = flat[keep], doc[keep]
    order = np.lexsort((flat, doc))
    flat, doc = flat[order], doc[order]
    first = np.ones(len(flat), dtype=bool)
    first[1:] = (flat[1:] != flat[:-1]) | (doc[1:] != doc[:-1])
    return flat[first]
