"""
Step 4 (the INDEX notes (not in this repository) section 1, section 6 item 2): fingerprints of token n-grams, df over documents and
the admission of keys, on a toy corpus where every count is known by hand.
"""

import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from textindex import (Index, admit, count_codes, doc_unique_codes, merge_counts,  # noqa: E402
                       ngram_codes, ngram_codes_torch, pack, unpack)

EOT, V = 0, 20


def test_pack_is_exact_and_lengths_do_not_collide():
    seen = {}
    for ng in [(1,), (0, 1), (0, 0, 1), (19, 19, 19), (5, 3), (5, 3, 0)]:
        c = pack(ng, V)
        assert unpack(c, V) == ng
        assert c not in seen
        seen[c] = ng


def test_codes_end_at_their_position_and_never_cross_an_eot():
    toks = [EOT, 4, 5, 6, EOT, 7, 8]
    c = ngram_codes(toks, EOT, V)
    assert c[3, 0] == pack((6,), V) and c[3, 1] == pack((5, 6), V) and c[3, 2] == pack((4, 5, 6), V)
    assert c[1, 0] == pack((4,), V) and c[1, 1] == -1 and c[1, 2] == -1      # would contain the EOT
    assert (c[0] == -1).all() and (c[4] == -1).all()                         # the EOT itself is no key
    assert c[6, 1] == pack((7, 8), V) and c[6, 2] == -1
    t = ngram_codes_torch(torch.tensor([toks, toks[::-1]]), EOT, V)
    assert np.array_equal(t[0].numpy(), c)
    assert np.array_equal(t[1].numpy(), ngram_codes(toks[::-1], EOT, V))


def test_the_first_positions_of_an_array_have_no_long_ngrams():
    c = ngram_codes([3, 4, 5], EOT, V)
    assert c[0, 1] == -1 and c[0, 2] == -1 and c[1, 2] == -1 and c[2, 2] == pack((3, 4, 5), V)


def test_df_counts_documents_not_occurrences():
    # doc 1: "a b a b"  doc 2: "a c"  doc 3: "b"
    a, b, c_ = 1, 2, 3
    toks = [EOT, a, b, a, b, EOT, a, c_, EOT, b]
    codes, df = count_codes(doc_unique_codes(toks, EOT, V))
    got = {unpack(k, V): int(n) for k, n in zip(codes, df)}
    assert got[(a,)] == 2 and got[(b,)] == 2 and got[(c_,)] == 1
    assert got[(a, b)] == 1 and got[(b, a)] == 1 and got[(a, b, a)] == 1 and got[(a, c_)] == 1
    # merging two halves of the stream is the same as counting it whole
    left, right = toks[:5], toks[5:]
    m = merge_counts([count_codes(doc_unique_codes(left, EOT, V)),
                      count_codes(doc_unique_codes(right, EOT, V))])
    assert np.array_equal(m[0], codes) and np.array_equal(m[1], df)


def test_admission_on_a_toy_corpus():
    """ 100 documents "the <name> was <value>": the template is in every document, each name in two,
    each value in ten; one singleton key. k_min = 2 drops the singleton, df_max = 0.2 drops the
    template, names and values pass. """
    the, was, single = 1, 2, 3
    names = list(range(4, 54))          # 50 names, each in 2 documents
    values = list(range(54, 64))        # 10 values, each in 10 documents
    toks = []
    for d in range(100):
        toks += [EOT, the, names[d // 2], was, values[d % 10]]
    toks += [EOT, single]
    n_docs = 101
    codes, df = count_codes(doc_unique_codes(toks, EOT, V * 4))
    ok = admit(codes, df, n_docs, k_min=2, df_max=0.2)
    adm = {unpack(k, V * 4) for k in codes[ok]}
    assert (the,) not in adm and (was,) not in adm and (the, names[0]) in adm
    assert (single,) not in adm
    assert all((n,) in adm for n in names) and all((v,) in adm for v in values)
    assert (names[0], was) in adm and (was, values[0]) in adm
    idx = Index(codes[ok], df[ok], V * 4, EOT, n_docs, 2, 0.2)
    r = idx.rows([pack((names[3],), V * 4), pack((the,), V * 4), -1])
    assert r[0] >= 0 and r[1] == -1 and r[2] == -1
    assert idx.codes[r[0]] == pack((names[3],), V * 4)


def _toy_index(seed=0, vocab=12, n_keys=60):
    rng = np.random.default_rng(seed)
    toks = rng.integers(1, vocab, size=4000)
    toks[rng.random(4000) < 0.1] = EOT
    codes, df = count_codes(doc_unique_codes(toks, EOT, vocab))
    pick = np.sort(rng.choice(len(codes), size=min(n_keys, len(codes)), replace=False))
    return Index(codes[pick], df[pick], vocab, EOT, 1, 1, 1.0)


def test_candidates_are_causal_document_scoped_and_a_set():
    from textindex import candidates_reference, candidates_torch
    idx = _toy_index()
    rng = np.random.default_rng(1)
    batch = rng.integers(1, idx.vocab, size=(4, 40))
    batch[rng.random((4, 40)) < 0.08] = EOT
    rows, mask = candidates_torch(torch.tensor(batch), torch.tensor(idx.codes), EOT, idx.vocab)
    for b in range(4):
        ref = candidates_reference(batch[b].tolist(), idx)
        for t in range(40):
            got = rows[b][mask[b, t]].tolist()
            assert len(got) == len(set(got)), 'a row is a candidate once'
            assert set(got) == ref[t], (b, t)


def test_a_key_is_not_active_before_its_last_token():
    from textindex import candidates_torch
    V_ = 30
    key = (5, 6, 7)
    idx = Index(np.array([pack(key, V_)]), None, V_, EOT, 1, 1, 1.0)
    seq = torch.tensor([[EOT, 1, 5, 6, 7, 2, EOT, 3]])
    rows, mask = candidates_torch(seq, torch.tensor(idx.codes), EOT, V_)
    has = mask[0].any(-1).tolist()
    assert has == [False, False, False, False, True, True, False, False]


def test_form_homogeneity_by_word_class():
    from textindex import ENTITY, LOWER, form_homogeneous, token_form_classes
    vocab = ['<eot>', ' K', 'al', ' was', ' born', '.', ' 1953', 'or', ' the', ',']
    #          0       1     2      3        4       5     6        7     8       9
    stream = [0, 1, 2, 7, 3, 4, 5, 0, 8, 7, 4]      # 'or' after ' the' (lower) once, inside ' K..' once; 'al' only in ' K'
    cls, st = token_form_classes(vocab, stream)
    assert cls[1] == ENTITY and cls[2] == ENTITY and cls[3] == LOWER and cls[6] == ENTITY and cls[5] == LOWER
    assert st['in_both_classes'] == 1                 # 'or'
    V = len(vocab)
    keys = [pack((1, 2), V), pack((1, 2, 7), V), pack((2, 3), V), pack((3, 4, 5), V), pack((6,), V),
            pack((4, 6), V), pack((3,), V)]
    ok = form_homogeneous(np.array(keys), cls, V)
    assert ok.tolist() == [True, True, False, True, True, False, True]


def test_form_classes_by_type_and_sentence_start():
    from textindex import ENTITY, LOWER, form_classes, form_counts
    vocab = ['<eot>', 'D', 'o', ' Kal', ' was', '.', ' 1953', '?', ' Bob', ' Kal', 'in']
    #          0      1    2     3        4      5     6        7     8       9      10
    E = 0
    # 'D' always opens a document ("Do ..."); ' Bob' opens sentences 1 of 3 times; 'o' continues 'D' (2x) and ' Kal' (1x)
    stream = [E, 1, 2, 3, 7, E, 1, 2, 8, 4, 5, 8, 4, E, 4, 8, 6, 3, 2, 5]
    cls, rep = form_classes(vocab, *form_counts(stream, vocab, E))
    assert cls[1] == LOWER and ('D', 2, 1.0) in rep['demoted']        # >= 90 % at a start
    assert cls[8] == ENTITY and cls[3] == ENTITY and cls[6] == ENTITY
    assert cls[2] == LOWER                    # 'o': 2 votes from 'D' (lower) against 1 from ' Kal'
    assert cls[4] == LOWER and cls[5] == LOWER


def test_maximal_entity_ngrams_only():
    from textindex import candidates_reference, candidates_torch
    V_ = 30
    # entity tokens 5 6 7 (a name), lower token 2; keys: 5, 6, 7, (5,6), (6,7), (5,6,7), 2, (2,5)
    keys = [(5,), (6,), (7,), (5, 6), (6, 7), (5, 6, 7), (2,), (7, 2)]
    codes = np.array(sorted(pack(k, V_) for k in keys))
    idx = Index(codes, None, V_, EOT, 1, 1, 1.0)
    ent = np.array([all(t in (5, 6, 7) for t in unpack(c, V_)) for c in codes])
    seq = [EOT, 2, 5, 6, 7, 2, 2, EOT, 6, 2]
    rows, mask = candidates_torch(torch.tensor([seq]), torch.tensor(codes), EOT, V_, row_entity=torch.tensor(ent))
    ref = candidates_reference(seq, idx, entity=ent)
    name = lambda rs: {unpack(codes[r], V_) for r in rs}
    for t in range(len(seq)):
        assert set(rows[0][mask[0, t]].tolist()) == ref[t], t
    assert name(ref[2]) == {(2,), (5,)}
    assert name(ref[3]) == {(2,), (5, 6)}                         # 5 and 6 are inside the active (5, 6)
    assert name(ref[4]) == {(2,), (5, 6, 7)}
    assert name(ref[5]) == {(2,), (5, 6, 7), (7, 2)}              # (7, 2) is not an entity n-gram
    assert name(ref[8]) == {(6,)}                                 # a new document: 6 alone is maximal
    rng = np.random.default_rng(3)
    for _ in range(5):
        seq = rng.choice([EOT, 2, 5, 6, 7], size=40).tolist()
        rows, mask = candidates_torch(torch.tensor([seq]), torch.tensor(codes), EOT, V_, row_entity=torch.tensor(ent))
        ref = candidates_reference(seq, idx, entity=ent)
        for t in range(len(seq)):
            assert set(rows[0][mask[0, t]].tolist()) == ref[t], (seq, t)
