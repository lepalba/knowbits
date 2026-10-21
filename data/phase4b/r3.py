"""
Phase 4b, R3 (the KEYS notes (not in this repository); owner 15.10: only on EVALUATION queries -- κ-real and PopQA; training reads R1): a word of a query that is not
in the stream's lexicon is read as the nearest admitted word by Levenshtein (<= 1 for length <= 6, <= 2 longer; several candidates -- the
larger df, then the smaller id); a word of the lexicon is never corrected. Symmetric deletes (SymSpell) over the admitted words, the
candidates verified by the true distance. The share of corrections is a record.
"""

from __future__ import annotations


def max_dist(word):
    return 1 if len(word) <= 6 else 2


def levenshtein(a, b, cap=3):
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        if min(cur) > cap:
            return cap + 1
        prev = cur
    return prev[-1]


def deletes(word, d):
    out, frontier = {word}, {word}
    for _ in range(d):
        frontier = {w[:i] + w[i + 1:] for w in frontier for i in range(len(w))}
        out |= frontier
    return out


class Corrector:
    def __init__(self, words, df):
        """ words -- the admitted words (normalized strings); df -- their df (same order) """
        self.words, self.df = list(words), list(df)
        self.index = {}
        for k, w in enumerate(self.words):
            for x in deletes(w, 2):
                self.index.setdefault(x, []).append(k)

    def correct(self, word):
        """ -> the corrected admitted word, or None (no admitted word within the distance) """
        d = max_dist(word)
        cand = set()
        for x in deletes(word, d):
            cand.update(self.index.get(x, ()))
        best = None
        for k in sorted(cand):
            w = self.words[k]
            if levenshtein(word, w, d) <= d and (best is None or self.df[k] > self.df[best]):
                best = k
        return None if best is None else self.words[best]


def admitted_words(keys, lex, df_text):
    """ the admitted one-word keys of an index as (words, df): the hashed code of every lexicon word against the admitted codes """
    import numpy as np
    import torch
    import wordkeys as wk
    ids = torch.arange(len(lex.strings))
    codes = wk.hash_code([ids], 1).numpy()
    adm = keys.codes.numpy()
    at = np.searchsorted(adm, codes).clip(0, len(adm) - 1)
    ok = adm[at] == codes
    return [lex.strings[i] for i in np.flatnonzero(ok)], df_text[at[ok]].tolist()


def query_entries(keys, tok, texts, corrector, lex):
    """ R3 over evaluation queries: -> ({token-tuple hash: word id} for the corrected out-of-lexicon words, stats) """
    import torch
    import wordkeys as wk
    sid = {s: i for i, s in enumerate(lex.strings)}
    known = set(keys.lex_hash.tolist())
    entries, n_words, n_oov, n_corr = {}, 0, 0, 0
    for t in texts:
        ids = [tok.eot_id] + tok.encode(t)
        w = wk.words(torch.tensor([ids]), keys.kinds)
        for j in range(int(w['start'].sum())):
            if not bool(w['w_valid'][0, j]):
                continue
            n_words += 1
            h = int(w['w_hash'][0, j])
            if h in known:
                continue
            n_oov += 1
            s, e = int(w['w_start'][0, j]), int(w['w_end'][0, j])
            c = corrector.correct(wk.normalize(tok.decode(ids[s:e + 1])))
            if c is not None:
                entries[h] = sid[c]
                n_corr += 1
    return entries, {'words': n_words, 'out_of_lexicon': n_oov, 'corrected': n_corr, 'corrected_share': n_corr / max(1, n_words)}
