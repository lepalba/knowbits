"""
Step 4 (the INDEX notes (not in this repository) section 1): the address without an oracle -- the token n-grams of a document as the
keys of an inverted index. Everything here is deterministic and has no trainable part; the memory
(memory.py, IndexMemory) only reads what this module decides.

    document (BPE ids) -> keys: every n-gram of 1..3 tokens that does not cross a document boundary
                       -> fingerprint: a 64-bit code of the id tuple
                       -> admission: k_min <= df <= df_max · (number of documents)
                       -> posting: term_id -> row_id (row_id = term_id at step 4, no merging)

**The fingerprint is an exact packing, not a mixing hash.** code = ((t_1·V + t_2)·V + t_3)·4 + n for an
n-gram t_1..t_n over a vocabulary of V ids: with V = 8192 it takes 41 bits, with a GPT-2 vocabulary 49.
Lookups go by binary search over the sorted admitted codes (`np.searchsorted` / `torch.searchsorted`),
so the hash would buy nothing a sorted array does not, and an exact code has no collisions by
construction. The spec allows "xxhash64 or an analogue"; this is the analogue, written down as such.

df(key) is the number of DIFFERENT DOCUMENTS the key occurs in (a key repeated inside one document is
counted once); a document is the span between two EOT tokens.
"""

from __future__ import annotations

import numpy as np
import torch

NMAX = 3          # n-grams of 1..NMAX tokens
LEN_BITS = 2      # the length n is packed into the low bits


def _check_vocab(vocab):
    assert (vocab ** NMAX) << LEN_BITS < 1 << 62, f'vocab {vocab}: codes would overflow int64'


def pack(ngram, vocab):
    """ The code of one n-gram given as a tuple of ids (tests, class tables). """
    c = 0
    for t in ngram:
        c = c * vocab + int(t)
    return (c << LEN_BITS) | len(ngram)


def unpack(code, vocab):
    n = int(code) & ((1 << LEN_BITS) - 1)
    c = int(code) >> LEN_BITS
    out = []
    for _ in range(n):
        out.append(c % vocab)
        c //= vocab
    return tuple(reversed(out))


def ngram_codes(tokens, eot, vocab, nmax=NMAX):
    """ (L, nmax) int64: column n-1 holds the code of the n-gram ENDING at each position, -1 where
    it would start before the array or contain an EOT. numpy, for the corpus pass. """
    _check_vocab(vocab)
    x = np.asarray(tokens, dtype=np.int64)
    L = len(x)
    out = np.full((L, nmax), -1, dtype=np.int64)
    is_eot = x == eot
    c = np.zeros(L, dtype=np.int64)
    bad = np.zeros(L, dtype=bool)
    for n in range(1, nmax + 1):
        # the n-gram ending at s is x[s-n+1 .. s]; extend the (n-1)-gram ending at s by x[s-n+1] in front
        first = np.empty(L, dtype=np.int64)
        first[:n - 1] = 0
        first[n - 1:] = x[:L - n + 1]
        c = c + first * vocab ** (n - 1)
        b_first = np.ones(L, dtype=bool)
        b_first[n - 1:] = is_eot[:L - n + 1]
        bad = bad | b_first
        out[:, n - 1] = np.where(bad, -1, (c << LEN_BITS) | n)
    return out


def ngram_codes_torch(idx, eot, vocab, nmax=NMAX):
    """ The same on a (B, T) batch, on the batch's device: (B, T, nmax), -1 where invalid. """
    _check_vocab(vocab)
    x = idx.to(torch.long)
    B, T = x.shape
    out = torch.full((B, T, nmax), -1, dtype=torch.long, device=x.device)
    is_eot = x == eot
    c = torch.zeros_like(x)
    bad = torch.zeros_like(is_eot)
    for n in range(1, nmax + 1):
        first = torch.zeros_like(x)
        first[:, n - 1:] = x[:, :T - n + 1]
        c = c + first * vocab ** (n - 1)
        b_first = torch.ones_like(is_eot)
        b_first[:, n - 1:] = is_eot[:, :T - n + 1]
        bad = bad | b_first
        out[:, :, n - 1] = torch.where(bad, torch.full_like(c, -1), (c << LEN_BITS) | n)
    return out


def doc_unique_codes(tokens, eot, vocab, nmax=NMAX):
    """ The codes of a flat stream of documents, one entry per (document, key): what df counts.
    Documents are separated by EOT; the tokens before the first EOT form a document too. """
    codes = ngram_codes(tokens, eot, vocab, nmax)
    doc = np.cumsum(np.asarray(tokens) == eot)
    doc = np.repeat(doc, nmax)
    flat = codes.reshape(-1)
    keep = flat >= 0
    flat, doc = flat[keep], doc[keep]
    order = np.lexsort((flat, doc))
    flat, doc = flat[order], doc[order]
    first = np.ones(len(flat), dtype=bool)
    first[1:] = (flat[1:] != flat[:-1]) | (doc[1:] != doc[:-1])
    return flat[first]


def count_codes(codes):
    """ sorted unique codes and their counts """
    return np.unique(codes, return_counts=True)


def merge_counts(parts):
    """ [(codes, counts), ...] -> (codes, counts) summed over the parts """
    parts = [p for p in parts if len(p[0])]
    if not parts:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    codes = np.concatenate([p[0] for p in parts])
    counts = np.concatenate([p[1] for p in parts]).astype(np.int64)
    u, inv = np.unique(codes, return_inverse=True)
    return u, np.bincount(inv, weights=counts, minlength=len(u)).astype(np.int64)


def admit(codes, df, n_docs, k_min=2, df_max=0.02):
    """ boolean mask over `codes`: k_min <= df <= df_max · n_docs (the INDEX notes (not in this repository) section 1.1) """
    return (df >= k_min) & (df <= df_max * n_docs)


class Index:
    """ The admitted keys: sorted codes; term_id = row_id = the rank of the code. """

    def __init__(self, codes, df=None, vocab=None, eot=None, n_docs=None, k_min=None, df_max=None):
        codes = np.asarray(codes, dtype=np.int64)
        assert np.all(codes[1:] > codes[:-1]), 'admitted codes must be sorted and unique'
        self.codes, self.df = codes, (None if df is None else np.asarray(df, dtype=np.int64))
        self.vocab, self.eot, self.n_docs, self.k_min, self.df_max = vocab, eot, n_docs, k_min, df_max

    def __len__(self):
        return len(self.codes)

    def rows(self, codes):
        """ row of each code, -1 where the code is not admitted (or is -1) """
        codes = np.asarray(codes, dtype=np.int64)
        at = np.searchsorted(self.codes, codes).clip(max=max(len(self.codes) - 1, 0))
        hit = (codes >= 0) & (len(self.codes) > 0) & (self.codes[at] == codes)
        return np.where(hit, at, -1)

    def save(self, path, **extra):
        np.savez(path, codes=self.codes, df=self.df if self.df is not None else np.zeros(0),
                 vocab=self.vocab, eot=self.eot, n_docs=self.n_docs, k_min=self.k_min,
                 df_max=self.df_max, **extra)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        df = z['df'] if len(z['df']) else None
        return cls(z['codes'], df, int(z['vocab']), int(z['eot']), int(z['n_docs']),
                   int(z['k_min']), float(z['df_max']))


def maximal_kill(x_codes, hit_entity, nmax=NMAX):
    """ I-att-max (the INDEX notes (not in this repository) section 1.4): for every event (n-gram ending at s, length n) the first position from which a
    LONGER admitted entity n-gram containing it is active (it ends at s + d, d = 0..nmax-1, starts no later) -- the event stops
    being a candidate from then on; T (never) when there is none. hit_entity: (B, T, nmax) admitted entity n-grams. -> (B, T, nmax) """
    B, T, _ = hit_entity.shape
    kill = torch.full((B, T, nmax), T, dtype=torch.long, device=hit_entity.device)
    pos = torch.arange(T, device=hit_entity.device)[None, :]
    for n1 in range(1, nmax + 1):
        for d in range(nmax - 1, -1, -1):              # the smallest d wins: written last
            n2_min = max(n1 + d, n1 + 1)
            if n2_min > nmax or d >= T:
                continue
            cont = hit_entity[:, d:, n2_min - 1:].any(-1)          # (B, T-d): some long enough n-gram ends at s + d
            k = kill[:, :T - d, n1 - 1]
            kill[:, :T - d, n1 - 1] = torch.where(cont, (pos[:, :T - d] + d).expand_as(k), k)
    return kill


def window_ends(rows, pos, ev_doc, window):
    """ phase 4a (owner 11.10, the PHASE4 notes (not in this repository) 1.3 amended): the exclusive end of every event's activity under the causal window W --
    min(pos + W, the position of the next event of the same row in the same document); a row is then a candidate of t once, iff
    one of its occurrences activated in (t - W, t]. rows, pos, ev_doc: (B, E); invalid events (row < 0) get end 0. """
    B, E = rows.shape
    valid = (rows >= 0) & (pos >= 0)
    big = int(pos.max().item()) + window + 2 if pos.numel() else window + 2
    R = int(rows.max().item()) + 2 if rows.numel() else 2
    key = (ev_doc.clamp_min(0) * R + (rows + 1)) * big + pos.clamp_min(0)
    key = torch.where(valid, key, torch.full_like(key, torch.iinfo(torch.long).max))
    skey, order = key.sort(dim=1)
    grp = skey // big
    sp = skey % big
    nxt = torch.full_like(sp, torch.iinfo(torch.long).max // 4)
    same = grp[:, 1:] == grp[:, :-1]
    nxt[:, :-1] = torch.where(same, sp[:, 1:], nxt[:, :-1])
    end_sorted = torch.minimum(sp + window, nxt)
    ends = torch.zeros_like(pos).scatter(1, order, end_sorted)
    return torch.where(valid, ends, torch.zeros_like(ends))


def candidates_torch(idx, codes, eot, vocab, nmax=NMAX, row_entity=None, c=None, code_row=None, window=0):
    """ The causal candidates of every position of a (B, T) batch (the INDEX notes (not in this repository) section 1).

    Events are the n-grams ending at each position, (B, E = T·nmax): `rows` -- the row of the key,
    -1 if it is not admitted. mask (B, T, E) is True where event e is a candidate of position t:
    its key is admitted, its n-gram ends at s <= t (the key is active once its tokens are seen), s is
    in the same document as t (documents are cut at EOT; the first tokens of a row before any EOT
    form a document), and it is the FIRST occurrence of that row in the document -- the candidates
    are a set of rows, a key seen twice is one candidate. Shapes are fixed (no data-dependent
    size), so the function compiles. -> rows (B, E), mask (B, T, E).

    Step 6 (the KEYS notes (not in this repository)): `c` -- precomputed event codes (B, T, nmax), the code of the key that ACTIVATES at each position
    (wordkeys.ngram_codes, rule R1), instead of the token n-grams; `code_row` -- (len(codes),) the row of every admitted code
    (the alias table: several codes, one row); the candidates are then a set of ROWS, a row reached by two keys in one document
    is one candidate. """
    x = idx.to(torch.long)
    B, T = x.shape
    E = T * nmax
    c = (ngram_codes_torch(x, eot, vocab, nmax) if c is None else c).reshape(B, E)
    R = len(codes)
    at = torch.searchsorted(codes, c.clamp_min(0)).clamp_max(max(R - 1, 0))
    hit = (c >= 0) & (codes[at] == c) if R else torch.zeros_like(c, dtype=torch.bool)
    rows = torch.where(hit, at if code_row is None else code_row[at], torch.full_like(at, -1))
    doc = (x == eot).long().cumsum(1)                                        # (B, T)
    ev_doc = doc.repeat_interleave(nmax, dim=1)                              # (B, E)
    ev = torch.arange(E, device=x.device)
    # first occurrence of (document, row): sort by (document, row, event) and keep group heads
    key = (ev_doc * (R + 1) + (rows + 1)) * E + ev
    skey, order = key.sort(dim=1)
    grp = skey // E
    head = torch.ones_like(grp, dtype=torch.bool)
    head[:, 1:] = grp[:, 1:] != grp[:, :-1]
    first = torch.zeros_like(head).scatter(1, order, head)
    ev_pos = ev // nmax                                                      # where the n-gram ends
    t = torch.arange(T, device=x.device)
    if window:
        # phase 4a: every occurrence is an event, active on [a, min(a + W, next occurrence of the row in the document))
        ok = hit
        ends = window_ends(torch.where(hit, rows, -1), ev_pos.expand(B, E), ev_doc, window)
        mask = (ok[:, None, :] & (ev_pos[None, None, :] <= t[None, :, None]) & (t[None, :, None] < ends[:, None, :])
                & (ev_doc[:, None, :] == doc[:, :, None]))
    else:
        ok = hit & first                                                     # (B, E)
        mask = (ok[:, None, :] & (ev_pos[None, None, :] <= t[None, :, None])
                & (ev_doc[:, None, :] == doc[:, :, None]))
    if row_entity is not None:                          # I-att-max: only maximal active entity n-grams
        ent = hit & row_entity[at]
        kill = maximal_kill(None, ent.reshape(B, T, nmax), nmax).reshape(B, E)
        mask = mask & ~(ent[:, None, :] & (kill[:, None, :] <= t[None, :, None]))
    return rows, mask


def candidates_reference(tokens, index, nmax=NMAX, entity=None):
    """ Brute force for the tests: per position, the set of rows of the admitted n-grams ending at or
    before it inside its document. With `entity` (row -> bool), I-att-max: an entity row is dropped at t if its FIRST
    occurrence in the document is contained in a longer admitted entity n-gram that ends at or before t. """
    out, first, spans, doc0 = [], {}, [], 0
    for t in range(len(tokens)):
        if tokens[t] == index.eot:
            first, spans, doc0 = {}, [], t + 1
            out.append(set())
            continue
        for n in range(1, nmax + 1):
            s0 = t - n + 1
            if s0 < doc0:
                continue
            r = int(index.rows([pack(tokens[s0:t + 1], index.vocab)])[0])
            if r >= 0:
                first.setdefault(r, (s0, t))
                if entity is not None and entity[r]:
                    spans.append((s0, t))
        cur = set(first)
        if entity is not None:
            cur = {r for r in cur if not (entity[r] and any(a <= first[r][0] and first[r][1] <= b and b - a > first[r][1] - first[r][0]
                                                            for a, b in spans))}
        out.append(cur)
    return out


def doc_events(tokens, codes, eot, vocab, nmax=NMAX):
    """ Stage 1 precomputed (owner's note to section 1.2, 08.10): the candidate list of every document of a flat stream,
    once per document -- the rows of its admitted keys with their ACTIVATION positions (where the n-gram ends), each row at
    its first occurrence in the document only. -> (pos int64 stream positions, row int32), sorted by position. """
    c = ngram_codes(tokens, eot, vocab, nmax).reshape(-1)
    R = len(codes)
    at = np.searchsorted(codes, np.maximum(c, 0)).clip(max=max(R - 1, 0))
    hit = (c >= 0) & (codes[at] == c) if R else np.zeros(len(c), dtype=bool)
    ev = np.flatnonzero(hit)
    pos, row = ev // nmax, at[ev].astype(np.int64)
    doc = np.cumsum(np.asarray(tokens) == eot)[pos]
    order = np.lexsort((pos, row, doc))                 # by document, row, then position
    d, r = doc[order], row[order]
    first = np.ones(len(order), dtype=bool)
    first[1:] = (d[1:] != d[:-1]) | (r[1:] != r[:-1])
    keep = np.sort(order[first])                       # back to stream order (ev is position-ordered)
    return pos[keep], row[keep].astype(np.int32)


# ---------------------------------------------------------------- form homogeneity (owner's deviation from section 1.1)
#
# A multi-token key is admitted only if all its tokens are of one class: ENTITY (the word starts with a capital letter or a
# digit) or LOWER (everything else). Single-token keys are not affected. The class belongs to the WORD: BPE cuts entity
# words into pieces (' Kalorin' -> ' K' 'al' 'or' 'in'), and a piece that continues a word ('al') takes the class of the
# words it occurs in -- by majority over a token stream, no generator involved. Other tokens without a leading space
# (punctuation) are LOWER, unless they start with a digit.

ENTITY, LOWER = 0, 1


def _own_class(s):
    c = s[1:2] if s.startswith(' ') else s[:1]
    return ENTITY if (c.isupper() or c.isdigit()) else LOWER


def token_form_classes(vocab_strings, stream):
    """ -> (class per token id (int8), stats): word-start tokens and punctuation by their own first character,
    word-continuation pieces (no leading space, a letter first) by the majority class of their words in `stream` """
    V = len(vocab_strings)
    own = np.array([_own_class(s) for s in vocab_strings], dtype=np.int8)
    is_cont = np.array([bool(s) and not s.startswith(' ') and s[0].isalpha() for s in vocab_strings])
    x = np.asarray(stream, dtype=np.int64)
    cont = is_cont[x]
    head = np.flatnonzero(~cont)                                    # every non-continuation token heads a segment
    seg = np.searchsorted(head, np.arange(len(x)), side='right') - 1
    ok = seg >= 0
    head_tok = np.where(ok, x[head[np.maximum(seg, 0)]], 0)
    starts_word = np.array([s.startswith(' ') for s in vocab_strings])[head_tok] & ok
    word_cls = own[head_tok]
    sel = cont & starts_word                                        # continuation pieces inside a word
    ent = np.bincount(x[sel & (word_cls == ENTITY)], minlength=V)
    low = np.bincount(x[sel & (word_cls == LOWER)], minlength=V)
    cls = own.copy()
    seen = (ent + low) > 0
    cls[is_cont & seen] = np.where(ent[is_cont & seen] >= low[is_cont & seen], ENTITY, LOWER)
    stats = {'continuation_tokens': int(is_cont.sum()), 'seen': int((is_cont & seen).sum()),
             'in_both_classes': int((is_cont & (ent > 0) & (low > 0)).sum()),
             'entity': int((cls == ENTITY).sum()), 'lower': int((cls == LOWER).sum())}
    return cls, stats


def form_homogeneous(codes, token_class, vocab):
    """ boolean per code: single-token, or all tokens of one class """
    codes = np.asarray(codes, dtype=np.int64)
    n = codes & ((1 << LEN_BITS) - 1)
    c = codes >> LEN_BITS
    first = None
    ok = np.ones(len(codes), dtype=bool)
    for k in range(NMAX):
        has = n > k                                                  # the k-th token from the end exists
        t = c % vocab
        cl = token_class[t]
        if first is None:
            first = cl
        else:
            ok &= ~has | (cl == first)
        c = c // vocab
    return ok


# ---------------------------------------------------------------- form classes by token TYPE (owner's refinement, 08.10)
#
# A capitalized token type is ENTITY only if fewer than START_MAX of its occurrences open a document or a sentence (first
# position of a document, or right after a token ending in . ? !); digits are ENTITY unconditionally; other types are LOWER.
# Word-continuation pieces (no leading space, a letter first, right after a token of the same word) take the class of the
# words they occur in (class of the word's first token), by majority; a tie -> ENTITY.

START_MAX = 0.9


def _type_flags(vocab_strings):
    st = [s.strip() for s in vocab_strings]
    return {
        'lead_space': np.array([s.startswith(' ') for s in vocab_strings]),
        'alpha_first': np.array([bool(s) and s[0].isalpha() for s in vocab_strings]),
        'ends_alnum': np.array([bool(s) and s[-1].isalnum() for s in vocab_strings]),
        'ends_sentence': np.array([bool(s) and s[-1] in '.?!' for s in st]),
        'upper': np.array([bool(s) and s[0].isupper() for s in st]),
        'digit': np.array([bool(s) and s[0].isdigit() for s in st]),
        'lower_alpha': np.array([bool(s) and s[0].isalpha() and not s[0].isupper() for s in st]),
    }


def form_counts(stream, vocab_strings, eot):
    """ per-stream counts: occurrences per type, occurrences at a document/sentence start, and (piece, head) pairs of
    word-continuation pieces with the first token of their word -> (tot, start, pair_codes, pair_counts) """
    f = _type_flags(vocab_strings)
    V = len(vocab_strings)
    x = np.asarray(stream, dtype=np.int64)
    prev = np.empty_like(x)
    prev[0] = eot
    prev[1:] = x[:-1]
    at_start = (prev == eot) | f['ends_sentence'][prev]
    at_start &= x != eot
    tot = np.bincount(x, minlength=V)
    start = np.bincount(x[at_start], minlength=V)
    cont = ~f['lead_space'][x] & f['alpha_first'][x] & (prev != eot) & f['ends_alnum'][prev] & (x != eot)
    head = np.flatnonzero(~cont)
    seg = np.searchsorted(head, np.arange(len(x)), side='right') - 1
    head_tok = x[head[np.maximum(seg, 0)]]
    sel = cont & (seg >= 0)
    pc, pn = np.unique(x[sel] * V + head_tok[sel], return_counts=True)
    return tot, start, pc, pn


def form_classes(vocab_strings, tot, start, pair_codes, pair_counts, start_max=START_MAX):
    """ -> (class per type int8, report) from form_counts summed over the stream """
    f = _type_flags(vocab_strings)
    V = len(vocab_strings)
    cls = np.full(V, LOWER, dtype=np.int8)
    share = np.where(tot > 0, start / np.maximum(tot, 1), 0.0)
    cls[f['digit']] = ENTITY
    cap = f['upper'] & ~f['digit']
    cls[cap & (share < start_max)] = ENTITY
    demoted = np.flatnonzero(cap & (tot > 0) & (share >= start_max))
    piece, head = pair_codes // V, pair_codes % V
    lower_piece = f['lower_alpha'][piece]
    ent = np.bincount(piece[lower_piece], weights=pair_counts[lower_piece] * (cls[head[lower_piece]] == ENTITY),
                      minlength=V)
    low = np.bincount(piece[lower_piece], weights=pair_counts[lower_piece] * (cls[head[lower_piece]] == LOWER),
                      minlength=V)
    voted = (ent + low) > 0
    cls[voted] = np.where(ent[voted] >= low[voted], ENTITY, LOWER)
    rep = {'start_max': start_max, 'capitalized_seen': int((cap & (tot > 0)).sum()),
           'demoted': [(vocab_strings[t], int(tot[t]), float(share[t])) for t in demoted],
           'pieces_voted': int(voted.sum()), 'pieces_entity': int((voted & (cls == ENTITY)).sum()),
           'pieces_both': int((voted & (ent > 0) & (low > 0)).sum()),
           'entity_types': int((cls == ENTITY).sum()), 'lower_types': int((cls == LOWER).sum())}
    return cls, rep


def key_entity(codes, token_class, vocab):
    """ boolean per code: every token of the key is of the ENTITY class (I-att-max, section 1.4) """
    codes = np.asarray(codes, dtype=np.int64)
    n = codes & ((1 << LEN_BITS) - 1)
    c = codes >> LEN_BITS
    ok = np.ones(len(codes), dtype=bool)
    for k in range(NMAX):
        has = n > k
        ok &= ~has | (token_class[c % vocab] == ENTITY)
        c = c // vocab
    return ok
