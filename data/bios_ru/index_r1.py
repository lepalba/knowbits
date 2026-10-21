"""
Step 6 (the BIOS_RU notes (not in this repository) 1.4-1.5, the KEYS notes (not in this repository) R1): the index of a bioS-RU stand -- the lexicon, df of every word n-gram key over
the documents of the training stream, the admission (k_min = 2, df_max = 0.02, the form rule with true-casing), the class table,
and the ORACLE ALIAS TABLE (the only oracle of the step): every admitted key that is a Russian form (any case) of a name n-gram
or a Russian value n-gram -> the row of the corresponding English key.

    lexicon      words of epochs 0 and 1 of the stream plus every name in every case and every evaluation question
    df           epochs 0..E-1 of the stream (seed of the run), a document = a biography realisation or a question
    form         per word: ENTITY if it starts with a digit, or if its capitalized occurrences outside a sentence start
                 outnumber its lower-case occurrences (true-casing over the case variants of one normalized word); else LOWER.
                 A multi-word key is admitted only if all its words are of one class.
    aliases      names: Russian word k <-> English word k (same order in both languages); values: the word alignment of the
                 translation (city, major: one word; university, employer: «Университет Соккрис» <-> 'Sokkris University';
                 date: '19 сентября 1951 года' <-> 'September 19, 1951', 'года' unaligned). A Russian n-gram gets the row of the
                 English n-gram whose words are exactly its aligned words, if that English n-gram is contiguous and admitted;
                 a Russian key aligned to two different English keys (by two people) is not aliased. Digits are the same
                 string in both languages -- the same key, no alias needed.

    python data/bios_ru/index_r1.py $D/bios/N80000_s1_ru25 --seed 1 --epochs 3600 --workers 8

Writes <stand>/index_r1_s<seed>.npz (codes, code_row, df, row_class, term_id; lexicon and token kinds), _df.npz, .json (tables).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import wordkeys as wk                                                   # noqa: E402
from data.bios_ru import lang                                                # noqa: E402
from data.bios_ru.stand import CLASS_NAMES, BiosRuData                       # noqa: E402
from data.bios.generate import ATTRS                                    # noqa: E402
from data.bios.loader import FIXED                                      # noqa: E402
from textindex import admit, merge_counts                               # noqa: E402

CLASSES = ('name_en', 'name_ru_nom', 'name_ru_obl', 'value_en', 'value_ru', 'template', 'mixed')
ENTITY, LOWER = 0, 1
_D = None


def _count(args):
    import torch
    torch.set_num_threads(1)                 # one thread per worker: the pool is the parallelism
    seed, epochs = args
    d, kinds, lex = _D
    parts, n_docs, unknown = [], 0, 0
    for e in epochs:
        toks = d.epoch_tokens(np.random.default_rng([seed, 1000 + e]), e)
        n_docs += int((toks == d.eot).sum())
        parts.append(np.unique(wk.doc_unique_codes(toks, kinds, lex, d.eot), return_counts=True))
        if len(parts) >= 8:
            parts = [merge_counts(parts)]
    return merge_counts(parts), n_docs


def count_df(d, kinds, lex, seed, epochs, workers, log):
    global _D
    _D = (d, kinds, lex)
    jobs = [(seed, list(range(s, min(s + 8, epochs)))) for s in range(0, epochs, 8)]
    parts, n_docs, t0 = [], 0, time.time()
    with mp.get_context('fork').Pool(workers) as pool:
        for k, (cnt, nd) in enumerate(pool.imap_unordered(_count, jobs)):
            parts.append(cnt)
            n_docs += nd
            if len(parts) >= 16:
                parts = [merge_counts(parts)]
            if (k + 1) % max(1, len(jobs) // 20) == 0:
                log(f"  df: {min((k + 1) * 8, epochs)}/{epochs} эпох, {time.time() - t0:.0f} с")
    codes, df = merge_counts(parts)
    return codes, df, n_docs


def word_ids_batch(texts, d, kinds, lex):
    """ word_ids_of for many texts in one pass: [ids of text 0, ids of text 1, ...] """
    import torch
    enc = [d.tok.encode(t) for t in texts]
    stream = np.concatenate([np.array([d.eot] + e, dtype=np.int64) for e in enc])
    x = torch.as_tensor(stream)[None, :]
    w = wk.words(x, torch.as_tensor(kinds))
    n = int(w['start'].sum())
    ids = wk.word_ids(w, *lex.tensors())[0][:n].numpy()
    st = w['w_start'][0][:n].numpy()
    seg = w['w_seg'][0][:n].numpy()
    doc = np.cumsum(stream == d.eot)[st] - 1
    out = [[] for _ in texts]
    for i, g, k in zip(ids.tolist(), seg.tolist(), doc.tolist()):
        out[k].append((i, g))            # (word id, segment): n-grams never cross punctuation (wordkeys)
    return out


def ngrams(words, nmax=3):
    """ [(start, n, tuple of ids)] of the word n-grams of [(id, segment)] -- inside one segment, known words only, as the
    runtime keys (wordkeys.ngram_codes) """
    out = []
    for s in range(len(words)):
        for n in range(1, nmax + 1):
            t = words[s:s + n]
            if len(t) == n and min(i for i, _ in t) >= 0 and len({g for _, g in t}) == 1:
                out.append((s, n, tuple(i for i, _ in t)))
    return out


def form_classes(d, kinds, lex, seed):
    """ per word id: ENTITY / LOWER by true-casing over epoch 0 """
    import torch
    toks = d.epoch_tokens(np.random.default_rng([seed, 1000]), 0)
    x = torch.as_tensor(toks.astype(np.int64))[None, :]
    w = wk.words(x, torch.as_tensor(kinds))
    ids = wk.word_ids(w, *lex.tensors())[0].numpy()
    st = w['w_start'][0].numpy()
    n = int(w['start'].sum())
    ids, st = ids[:n], st[:n]
    first_tok = toks[st]
    vocab = d.tok.vocab
    cap = np.array([vocab[t].strip()[:1].isupper() for t in range(len(vocab))])[first_tok]
    dig = np.array([vocab[t].strip()[:1].isdigit() for t in range(len(vocab))])[first_tok]
    prev = np.where(st > 0, toks[np.maximum(st - 1, 0)], d.eot)
    ends = np.array([bool(v.strip()) and v.strip()[-1] in '.?!' for v in vocab])
    at_start = (prev == d.eot) | ends[prev]
    W = len(lex)
    ok = ids >= 0
    cap_mid = np.bincount(ids[ok & cap & ~at_start], minlength=W)
    low = np.bincount(ids[ok & ~cap], minlength=W)
    digit = np.bincount(ids[ok & dig], minlength=W) > 0
    cls = np.where(digit | (cap_mid > low), ENTITY, LOWER).astype(np.int8)
    return cls, {'entity_words': int((cls == ENTITY).sum()), 'lower_words': int((cls == LOWER).sum())}


def homogeneous(codes, wcls, W):
    out = np.ones(len(codes), dtype=bool)
    for k, c in enumerate(codes):
        t = wk.unpack(int(c), W)
        if len(t) > 1:
            out[k] = len({int(wcls[i]) for i in t}) == 1
    return out


def class_sets(d, kinds, lex):
    """ class -> set of codes the generator can put there (for the record only) """
    W = len(lex)
    sets = {c: set() for c in CLASSES if c != 'mixed'}
    P = d.people
    groups = [('name_en', [' ' + p.name for p in P]), ('name_ru_nom', [' ' + lang.name_ru(p) for p in P]),
              ('name_ru_obl', [' ' + lang.name_ru(p, c) for p in P for c in ('gen', 'dat')]),
              ('value_en', sorted({' ' + p.values[a] for p in P for a in ATTRS})),
              ('value_ru', sorted({' ' + lang.value_ru(p, a) for p in P for a in ATTRS}))]
    for name, texts in groups:
        for ids in word_ids_batch(texts, d, kinds, lex):
            for _, _, t in ngrams(ids):
                sets[name].add(wk.pack(t, W))
    sets['name_ru_obl'] -= sets['name_ru_nom']
    pieces = sorted({d.tok.decode(ids.tolist()) for sk in (d.skeletons, d.skeletons_ru) for items in sk.values()
                     for kind, ids in items if kind == FIXED})
    for words in word_ids_batch(pieces, d, kinds, lex):
        for _, _, t in ngrams(words):
            sets['template'].add(wk.pack(t, W))
    return sets


def classify(codes, sets):
    cls = np.full(len(codes), CLASSES.index('mixed'), dtype=np.int8)
    for k in reversed(range(len(CLASSES) - 1)):
        cls[np.isin(codes, np.fromiter(sets[CLASSES[k]], dtype=np.int64))] = k
    return cls


def value_alignment(attr, p):
    """ (EN text, RU text, alignment RU word k -> EN word index or None) """
    en, ru = p.values[attr], lang.value_ru(p, attr)
    if attr == 'birth_date':
        return en, ru, [1, 0, 2, None]                   # '19 сентября 1951 года' <-> 'September 19, 1951'
    if attr in ('university', 'employer'):
        return en, ru, [1, 0]                            # «Университет Соккрис» <-> 'Sokkris University'
    return en, ru, [0]


def aliases(d, kinds, lex):
    """ RU code -> EN code for every Russian name / value n-gram whose words align exactly to a contiguous English n-gram
    (admission is decided afterwards, per row: the English code with all its Russian forms) """
    W = len(lex)
    prop, bad = {}, set()

    def offer(ru_words, en_words, align):
        if len(ru_words) != len(align):
            return
        en_ok = {(s, n): t for s, n, t in ngrams(en_words)}
        for s, n, t in ngrams(ru_words):
            al = align[s:s + n]
            if any(a is None for a in al):
                continue
            lo, hi = min(al), max(al)
            if hi - lo + 1 != n or len(set(al)) != n or (lo, n) not in en_ok:
                continue
            ru_c, en_c = wk.pack(t, W), wk.pack(en_ok[(lo, n)], W)
            if ru_c == en_c:
                continue
            if prop.get(ru_c, en_c) != en_c:
                bad.add(ru_c)
            prop[ru_c] = en_c

    P = d.people
    en_names = word_ids_batch([' ' + p.name for p in P], d, kinds, lex)
    for case in lang.CASES:
        for ru_ids, en_ids in zip(word_ids_batch([' ' + lang.name_ru(p, case) for p in P], d, kinds, lex), en_names):
            offer(ru_ids, en_ids, [0, 1, 2])
    pairs = sorted({value_alignment(a, p)[:2] + (a,) for p in P for a in ATTRS})
    al_of = {'birth_date': [1, 0, 2, None], 'university': [1, 0], 'employer': [1, 0]}
    en_v = word_ids_batch([' ' + en for en, _, _ in pairs], d, kinds, lex)
    ru_v = word_ids_batch([' ' + ru for _, ru, _ in pairs], d, kinds, lex)
    for (en, ru, a), e_ids, r_ids in zip(pairs, en_v, ru_v):
        offer(r_ids, e_ids, al_of.get(a, [0]))
    return {k: v for k, v in prop.items() if k not in bad}, len(bad)


def docs_by_language(d, epochs):
    """ (EN documents, RU documents) of epochs 0..E-1 of the stream, exactly: biographies by class (BI people alternate by
    (epoch + person) mod 2) and questions by the language draw of each epoch (BiosRuData.epoch_questions, its first draw) """
    lang = np.asarray(d.lang)
    bi = np.flatnonzero(lang == 2)
    n_en_cls, n_ru_cls = int((lang == 0).sum()), int((lang == 1).sum())
    en = ru = 0
    for e in range(epochs):
        bi_en = int(((e + bi) % 2 == 0).sum())
        q_ru = int((np.random.default_rng([d.seed, 7000, e]).random(d.q_per_epoch) < 0.5).sum())
        en += n_en_cls + bi_en + d.q_per_epoch - q_ru
        ru += n_ru_cls + (len(bi) - bi_en) + q_ru
    return en, ru


def code_language(codes, lex):
    """ per code: 1 Russian (a Cyrillic word), 0 English (a Latin word), -1 neither (digits only) """
    import re
    cyr, lat = re.compile('[а-яё]'), re.compile('[a-z]')
    wl = np.array([1 if cyr.search(w) else (0 if lat.search(w) else -1) for w in lex.strings])
    out = np.full(len(codes), -1, dtype=np.int8)
    W = len(lex)
    for k, c in enumerate(codes):
        ls = {int(wl[i]) for i in wk.unpack(int(c), W)}
        out[k] = 1 if 1 in ls else (0 if 0 in ls else -1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('stand')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--epochs', type=int, required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--k-min', type=int, default=2)
    ap.add_argument('--df-max', type=float, default=0.02)
    ap.add_argument('--counts', default=None)
    ap.add_argument('--df-max-rule', choices=('global', 'language'), default='global',
                    help="'language' (owner, 10.10): df_max · documents of the KEY's language (Cyrillic -> Russian documents, Latin ->"
                         " English, digits -> all); a row with its Russian forms -> all documents")
    ap.add_argument('--suffix', default='')
    a = ap.parse_args(argv)
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:7.0f} с] {s}", flush=True)
    d = BiosRuData(a.stand)
    kinds = wk.token_kinds(d.tok.vocab, specials=d.tok.specials)
    extra = [np.array([d.eot] + d.tok.encode(' ' + lang.name_ru(p, c))) for p in d.people for c in lang.CASES]
    for c in CLASS_NAMES:
        for l in ('en', 'ru'):
            for name in ('eval_pairs', 'eval_qa'):
                path = os.path.join(a.stand, f'{name}_{c}_{l}.jsonl')
                if os.path.exists(path):
                    extra += [np.array([d.eot] + d.tok.encode(r['q'] + r['a'])) for r in map(json.loads, open(path))]
    streams = [d.epoch_tokens(np.random.default_rng([a.seed, 1000 + e]), e) for e in (0, 1)]
    lex = wk.Lexicon.build(streams + [np.concatenate(extra)], kinds, d.tok.decode)
    W = len(lex)
    log(f"лексикон: {W} слов, {len(lex.tuple_hash)} кортежей токенов")
    stem = os.path.join(a.stand, f'index_r1_s{a.seed}{a.suffix}')
    if a.counts:
        z = np.load(a.counts)
        codes, df, n_docs = z['codes'], z['df'], int(z['n_docs'])
    else:
        codes, df, n_docs = count_df(d, kinds, lex, a.seed, a.epochs, a.workers, log)
        np.savez(os.path.join(a.stand, f'index_r1_s{a.seed}_df.npz'), codes=codes, df=df, n_docs=n_docs, epochs=a.epochs,
                 seed=a.seed)
    log(f"df: {len(codes):,} ключей, {n_docs:,} документов")
    wcls, frep = form_classes(d, kinds, lex, a.seed)
    al, n_bad = aliases(d, kinds, lex)
    # every code: the counted ones and the alias ones (df 0 if never seen -- e.g. the Russian forms of an EN person's name,
    # or the English name keys of an RU person, which no English document mentions)
    extra_codes = np.array(sorted((set(al) | set(al.values())) - set(codes.tolist())), dtype=np.int64)
    codes = np.concatenate([codes, extra_codes])
    df = np.concatenate([df, np.zeros(len(extra_codes), dtype=df.dtype)])
    order = np.argsort(codes)
    codes, df = codes[order], df[order]
    pos = {int(c): k for k, c in enumerate(codes.tolist())}
    form_ok = homogeneous(codes, wcls, W)
    # the df of a ROW: the English code plus all its Russian forms (documents are monolingual: no document counted twice)
    gdf = df.astype(np.int64).copy()
    for ru_c, en_c in al.items():
        if form_ok[pos[ru_c]]:                     # a Russian form that is not a key contributes nothing
            gdf[pos[en_c]] += int(df[pos[ru_c]])
    is_alias = np.zeros(len(codes), dtype=bool)
    is_alias[[pos[c] for c in al]] = True
    base = np.full(len(codes), float(n_docs))
    n_en = n_ru = None
    if a.df_max_rule == 'language':
        n_en, n_ru = docs_by_language(d, a.epochs)
        assert n_en + n_ru == n_docs, (n_en, n_ru, n_docs)
        cl = code_language(codes, lex)
        base = np.where(cl == 1, float(n_ru), np.where(cl == 0, float(n_en), float(n_docs)))
        group = np.zeros(len(codes), dtype=bool)
        group[[pos[c] for c in set(al.values())]] = True
        base_row = np.where(group, float(n_docs), base)          # a row with Russian forms spans both languages
    else:
        base_row = base
    row_ok = (gdf >= a.k_min) & (gdf <= a.df_max * base_row) & form_ok & ~is_alias
    ok_freq = (df >= a.k_min) & (df <= a.df_max * base)
    ok = row_ok.copy()
    for ru_c, en_c in al.items():
        if row_ok[pos[en_c]] and form_ok[pos[ru_c]]:
            ok[pos[ru_c]] = True
    sets = class_sets(d, kinds, lex)
    cls = classify(codes, sets)
    admitted = codes[ok]
    al = {k: v for k, v in al.items() if ok[pos[k]]}
    canon = np.array([c for c in admitted.tolist() if c not in al], dtype=np.int64)
    row_of = {int(c): r for r, c in enumerate(canon.tolist())}
    code_row = np.array([row_of[al.get(int(c), int(c))] for c in admitted.tolist()], dtype=np.int64)
    row_class = cls[[pos[int(c)] for c in canon]].astype(np.int8)
    tid = np.array([wk.term_id(lex.ngram_string(int(c))) for c in admitted], dtype=np.uint64)
    assert len(set(tid.tolist())) == len(tid), 'term_id collision'
    np.savez(stem + '.npz', codes=admitted, code_row=code_row, df=df[ok], row_df=gdf[[pos[int(c)] for c in canon]],
             row_class=row_class, term_id=tid,
             kinds=kinds, lex_hash=lex.tuple_hash, lex_id=lex.tuple_word, lex_words=W, n_docs=n_docs,
             k_min=a.k_min, df_max=a.df_max, epochs=a.epochs, seed=a.seed)
    lex.save(stem + '_lex.npz')
    tab = {}
    for k, name in enumerate(CLASSES):
        sel = cls == k
        tab[name] = {'keys': int(sel.sum()), 'admitted': int((sel & ok).sum()), 'by_own_df': int((sel & ok_freq).sum()),
                     'df_zero': int((sel & (df == 0)).sum()),
                     'below_k_min': int((sel & (df < a.k_min)).sum()),
                     'above_df_max': int((sel & (df > a.df_max * base)).sum()),
                     'aliased': int(np.isin(codes[sel & ok], np.fromiter(al, dtype=np.int64)).sum()) if al else 0}
    kinds_al = {}
    for ru_c in al:
        k = CLASSES[int(cls[pos[ru_c]])]
        kinds_al[k] = kinds_al.get(k, 0) + 1
    meta = {'stand': os.path.basename(os.path.normpath(a.stand)), 'seed': a.seed, 'epochs': a.epochs, 'n_docs': n_docs,
            'lexicon_words': W, 'lexicon_tuples': int(len(lex.tuple_hash)), 'keys_counted': int(len(codes)),
            'codes_admitted': int(ok.sum()), 'rows': int(len(canon)), 'aliases': len(al), 'aliases_by_class': kinds_al,
            'aliases_conflicting_dropped': n_bad, 'form': frep, 'classes': tab, 'seconds': round(time.time() - t0, 1),
            'df_max_rule': a.df_max_rule, 'n_docs_en': n_en, 'n_docs_ru': n_ru}
    with open(stem + '.json', 'w') as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    print(json.dumps(meta, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
