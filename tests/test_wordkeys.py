"""
Step 6 (the KEYS notes (not in this repository) R1, the BIOS_RU notes (not in this repository) section 7 item 2): word n-gram keys -- normalization, the words of a BPE stream,
the lexicon, the codes against a brute-force reference, and causality (a key never depends on a later token).
"""

import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import wordkeys as wk                                                   # noqa: E402

VOCAB = ['<eot>', ' Kal', 'orin', ' Mar', ' was', ' born', '.', '-', 'ta', ' 1963', ' Ivan', ' ivan', 'Ivan', ' on',
         ',', ' He', ' he', ' Ёж', 'ик', "'", 's', ' и']
EOT = 0
KINDS = torch.as_tensor(wk.token_kinds(VOCAB, specials=('<eot>',)))


def decode(ids):
    return ''.join(VOCAB[i] for i in ids)


def test_xxh64_reference_vectors():
    assert wk.xxh64(b'') == 0xEF46DB3751D8E999
    assert wk.xxh64(b'a') == 0xD24EC4F1A98C6E5B
    assert wk.xxh64(b'abc') == 0x44BC2CF5AD770999
    assert wk.xxh64(b'Nobody inspects the spammish repetition') == 0xFBCEA83C8A378BF1


def test_normalize():
    assert wk.normalize('Ёлка-Палка') == 'елкапалка'
    assert wk.normalize("O'Neil") == 'oneil'
    assert wk.normalize('ﬁle') == 'file'
    assert wk.normalize('Kalorin') == 'kalorin'


def reference_words(x):
    """ brute force: (start, end, tokens) of every word, by the rules in the module docstring """
    out, cur = [], None
    for t, tok in enumerate(x):
        k = int(KINDS[tok])
        nxt = int(KINDS[x[t + 1]]) if t + 1 < len(x) else -1
        alnum = k in (wk.START, wk.CONT)
        join = (k == wk.JOIN and cur is not None and cur[1] == t - 1 and int(KINDS[x[t - 1]]) in (wk.START, wk.CONT)
                and nxt == wk.CONT)
        if alnum and k == wk.CONT and cur is not None and cur[1] == t - 1:
            cur[1] = t
        elif join:
            cur[1] = t
        elif alnum:
            if cur is not None:
                out.append(cur)
            cur = [t, t, t == 0 and k == wk.CONT]
        else:
            if cur is not None:
                out.append(cur)
            cur = None
    if cur is not None:
        out.append(cur)
    return out


def seen_tuples(streams):
    return {tuple(x[a:b + 1]) for x in streams for a, b, cut in reference_words(x) if not cut}


def reference_codes(x, lex, seen, nmax=3):
    """ {(activation position, n): code}; a word has an id only if its token tuple was seen when the lexicon was built """
    W = len(lex)
    sid = {s: i for i, s in enumerate(lex.strings)}
    bnd = []
    words_at = set()
    for a_, b_, _ in reference_words(x):
        words_at |= set(range(a_, b_ + 1))
    seg, cur = [], 0
    for t, tok in enumerate(x):
        if t not in words_at and int(KINDS[tok]) != wk.SPACE:
            cur += 1
        seg.append(cur)
    doc = np.array(seg)
    ws = []
    for a, b, cut in reference_words(x):
        s = wk.normalize(decode(x[a:b + 1]))
        ok = not cut and tuple(x[a:b + 1]) in seen
        ws.append((a, b, sid[s] if ok else None))
    out = {}
    for j, (a, b, i) in enumerate(ws):
        act = b + 1
        if act < len(x) and int(KINDS[x[act]]) == wk.JOIN:
            act += 1
        if act >= len(x) or x[act] == EOT:
            continue
        for n in range(1, nmax + 1):
            if j - n + 1 < 0:
                break
            grp = ws[j - n + 1:j + 1]
            if any(g[2] is None for g in grp) or any(doc[g[0]] != doc[a] for g in grp):
                break
            out[(act, n)] = wk.pack([g[2] for g in grp], W)
    return out


def lexicon(streams):
    return wk.Lexicon.build(streams, KINDS.numpy(), decode)


def random_stream(rng, L=60):
    x = rng.integers(1, len(VOCAB), size=L)
    x[rng.random(L) < 0.08] = EOT
    return x.tolist()


def test_words_join_case_variants_and_joiners():
    #       EOT  Kal orin  -  ta   was  Ivan  ivan  .  He  he
    x = [EOT, 1, 2, 7, 8, 4, 10, 11, 6, 15, 16]
    lex = lexicon([x])
    w = wk.words(torch.tensor([x]), KINDS)
    spans = [(a, b) for a, b in zip(w['w_start'][0].tolist(), w['w_end'][0].tolist()) if a >= 0]
    assert spans == [(1, 4), (5, 5), (6, 6), (7, 7), (9, 9), (10, 10)]          # Kal-orin-ta is one word (joiner)
    assert 'kalorinta' in lex.strings and lex.strings.count('ivan') == 1 and lex.strings.count('he') == 1
    ids = wk.word_ids(w, *lex.tensors())[0].tolist()
    assert ids[2] == ids[3]                                                      # Ivan / ivan: one word id


def test_codes_equal_the_brute_force_reference():
    rng = np.random.default_rng(0)
    streams = [random_stream(rng) for _ in range(40)]
    lex = lexicon(streams[:30])                     # the last 10 contain words unseen by the lexicon
    seen = seen_tuples(streams[:30])
    lh, lw = lex.tensors()
    for x in streams:
        c = wk.ngram_codes(torch.tensor([x]), KINDS, lh, lw, len(lex), EOT)[0]
        got = {(t, n + 1): int(c[t, n]) for t in range(len(x)) for n in range(3) if c[t, n] >= 0}
        assert got == reference_codes(x, lex, seen)


def test_a_key_never_depends_on_a_later_token():
    rng = np.random.default_rng(1)
    streams = [random_stream(rng, 50) for _ in range(30)]
    lex = lexicon(streams)
    lh, lw = lex.tensors()
    for x in streams[:10]:
        base = wk.ngram_codes(torch.tensor([x]), KINDS, lh, lw, len(lex), EOT)[0]
        for t in range(0, len(x) - 1, 7):
            y = list(x)
            y[t + 1:] = rng.integers(1, len(VOCAB), size=len(x) - t - 1).tolist()
            other = wk.ngram_codes(torch.tensor([y]), KINDS, lh, lw, len(lex), EOT)[0]
            assert torch.equal(base[:t + 1], other[:t + 1]), t


def test_activation_is_the_token_after_the_word_and_the_window_cut_word_is_invalid():
    #       EOT Mar  was  born  .  He
    x = [EOT, 3, 4, 5, 6, 15]
    lex = lexicon([x])
    c = wk.ngram_codes(torch.tensor([x]), KINDS, *lex.tensors(), len(lex), EOT)[0]
    sid = {s: i for i, s in enumerate(lex.strings)}
    assert int(c[2, 0]) == wk.pack([sid['mar']], len(lex))                     # 'mar' activates at ' was'
    # '.' may join ('K.Smith'), so the end of 'born' is visible only at ' He'
    assert (c[4] < 0).all() and int(c[5, 2]) == wk.pack([sid['mar'], sid['was'], sid['born']], len(lex))
    assert (c[:2] < 0).all()
    c_end = wk.ngram_codes(torch.tensor([x[:5]]), KINDS, *lex.tensors(), len(lex), EOT)[0]
    assert (c_end[4] < 0).all()                                                 # the last word of a window never activates
    # a row that starts inside a word: 'orin' alone is not a word of the lexicon's word
    y = [2, 4, 5, 6]
    c2 = wk.ngram_codes(torch.tensor([y]), KINDS, *lexicon([x, [EOT, 1, 2, 4]]).tensors(), len(lexicon([x, [EOT, 1, 2, 4]])), EOT)[0]
    assert (c2[1] < 0).all()                                                    # nothing activates from the cut word


def test_the_corpus_pass_counts_documents_once():
    x = [EOT, 3, 4, 3, 4, 6, EOT, 3, 4, 6]
    lex = lexicon([x])
    codes = wk.doc_unique_codes(x, KINDS.numpy(), lex, EOT)
    sid = {s: i for i, s in enumerate(lex.strings)}
    mar = wk.pack([sid['mar']], len(lex))
    assert int((codes == mar).sum()) == 2                                       # two documents, 'Mar' twice in the first
    assert lex.ngram_string(wk.pack([sid['mar'], sid['was']], len(lex))) == 'mar was'


def test_hashed_codes_phase4():
    """ phase 4a: the hashed code depends only on the word ids and n (not on the position), differs between n-grams, stays
    positive below 2^62; the packed path (step 6) is unchanged by the flag """
    import torch
    from wordkeys import LEN_BITS, hash_code
    a = int(hash_code([torch.tensor(5), torch.tensor(7)], 2))
    b = int(hash_code([torch.tensor(7), torch.tensor(5)], 2))
    c = int(hash_code([torch.tensor(5)], 1))
    assert a != b and a != c and 0 <= a < 1 << 62 and a & ((1 << LEN_BITS) - 1) == 2
    big = torch.tensor([[3_000_000, 2_999_999, 17]])
    h = hash_code([big[:, 0], big[:, 1], big[:, 2]], 3)
    assert int(h) == int(hash_code([3_000_000, 2_999_999, 17], 3)) and int(h) >= 0
