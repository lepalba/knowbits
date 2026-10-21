"""
Phase 4a, the PHASE4 notes (not in this repository) section 1.3 (owner's decisions, the project log, 11.10 10:05 and 10:40): the R1 index of a mixed stream (data/phase4/
mix.py) -- the lexicon, the form classes, df of every key BY SOURCE (text / bioS: biographies and questions), the admission table
over k_text, the class table.

    keys      R1 (the KEYS notes (not in this repository)): word n-grams n <= 3 inside a punctuation segment, activation on the token after the last word;
              the HASHED code (wordkeys.hash_code, owner 10:40)
    lexicon   every word (token tuple) of the stream; normalized string (NFKC, lower case, ё -> е, joiners removed) -> word id
    form      per word id: ENTITY if it starts with a digit or its capitalized occurrences outside a sentence start outnumber its
              lower-case occurrences (true-casing, as steps 4 and 6); else LOWER. A key is ENTITY (all words ENTITY, n <= 3) or
              LOWER (all words LOWER, n <= 2 -- the owner's rule for lower-case text keys); MIXED keys and lower-case trigrams are
              never admitted: their df is not counted, only occurrences, and the distinct ones on a 1 % sample of text documents
    df        per source: the number of documents of the source holding the key (text; bioS = biographies + questions)
    admission df_s <= 0.02 · documents of s in EVERY source s; df_bioS >= 2 or df_text >= k_text (owner 10:40); k_text from the table
              so that the rows are <= 6M (one correction, recorded)
    classes   (record) names bioS (n-grams inside a name), values bioS (inside a value), entity text, lower text; bioS template keys

    python data/phase4/index.py $D/phase4/mix_4a --stand $D/phase4/stand_4a --tokenizer $D/phase4/tokenizer_16k.json --workers 12

Writes <mix>/index_r1.npz (codes, df_text, df_bio, shape, key_class, admitted for the chosen k_text; lexicon; token kinds),
index_r1_lex.npz, index_r1.json (tables).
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
from data.bios.generate import ATTRS                                    # noqa: E402
from data.phase4.mix import TEXT                                        # noqa: E402
from data.phase4.stand import Stand                                     # noqa: E402
from data.phase4.tokenizer import EOT, P4Tokenizer, _byte_decoder       # noqa: E402
from textindex import merge_counts                                      # noqa: E402

ENTITY, LOWER = 0, 1
SHAPE_ENTITY, SHAPE_LOWER = 0, 1
K_GRID = (2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200)
CLASS_NAMES = ('name_bios', 'value_bios', 'other_bios', 'entity_text', 'lower_text')
_G = {}


def chunk_ranges(lengths, max_tokens):
    out, lo, acc = [], 0, 0
    for k, n in enumerate(lengths.tolist()):
        acc += n
        if acc >= max_tokens:
            out.append((lo, k + 1))
            lo, acc = k + 1, 0
    if lo < len(lengths):
        out.append((lo, len(lengths)))
    return out


def _tokens(lo, hi):
    off, ln = _G['offset'], _G['length']
    a, b = int(off[lo]), int(off[hi - 1] + ln[hi - 1])
    return np.asarray(_G['mm'][a:b], dtype=np.int64), a


# ---------------------------------------------------------------- stage A: words, casing

def _words(job):
    import torch
    torch.set_num_threads(1)
    lo, hi = job
    toks, _ = _tokens(lo, hi)
    x = torch.as_tensor(toks)[None, :]
    w = wk.words(x, _G['kinds_t'])
    sel = w['w_valid'][0]
    h = w['w_hash'][0][sel].numpy()
    st = w['w_start'][0][sel].numpy()
    en = w['w_end'][0][sel].numpy()
    first = toks[st]
    cap, dig, ends = _G['cap'][first], _G['dig'][first], _G['ends']
    prev = np.where(st > 0, toks[np.maximum(st - 1, 0)], 0)
    at_start = (prev == 0) | ends[prev]
    u, idx, inv = np.unique(h, return_index=True, return_inverse=True)
    capmid = np.bincount(inv, weights=(cap & ~at_start), minlength=len(u)).astype(np.int64)
    low = np.bincount(inv, weights=~cap, minlength=len(u)).astype(np.int64)
    digit = np.bincount(inv, weights=dig, minlength=len(u)) > 0
    ex = [toks[st[i]:en[i] + 1].astype(np.uint16) for i in idx]
    return u, capmid, low, digit, ex


def build_lexicon(jobs, workers, tok, log):
    hs, cms, lws, dgs = [], [], [], []
    seen = np.zeros(0, dtype=np.int64)
    ex_h, ex = [], []                       # one example token tuple per new hash (memory: unique words only)
    with mp.get_context('fork').Pool(workers) as pool:
        for k, (u, cm, lw, dg, e) in enumerate(pool.imap(_words, jobs)):
            hs.append(u)
            cms.append(cm)
            lws.append(lw)
            dgs.append(dg)
            new = ~np.isin(u, seen)
            ex_h.append(u[new])
            ex += [e[i] for i in np.flatnonzero(new)]
            seen = np.union1d(seen, u[new])
            if (k + 1) % max(1, len(jobs) // 10) == 0:
                log(f'  слова: {k + 1}/{len(jobs)} кусков, кортежей {len(seen)}')
    h = np.concatenate(hs)
    u, inv = np.unique(h, return_inverse=True)
    capmid = np.bincount(inv, weights=np.concatenate(cms), minlength=len(u))
    low = np.bincount(inv, weights=np.concatenate(lws), minlength=len(u))
    digit = np.bincount(inv, weights=np.concatenate(dgs), minlength=len(u)) > 0
    eh = np.concatenate(ex_h)
    order = np.argsort(eh)
    assert np.array_equal(eh[order], u)
    dec = _G['tok_bytes']
    surf = [b''.join(dec[t] for t in ex[i].tolist()).decode('utf-8', errors='replace').strip() for i in order]
    norm = [wk.normalize(s) for s in surf]
    strings, word = np.unique(np.array(norm, dtype=object), return_inverse=True)
    W = len(strings)
    cm = np.bincount(word, weights=capmid, minlength=W)
    lw = np.bincount(word, weights=low, minlength=W)
    dg = np.bincount(word, weights=digit, minlength=W) > 0
    wcls = np.where(dg | (cm > lw), ENTITY, LOWER).astype(np.int8)
    lex = wk.Lexicon(u, word.astype(np.int32), strings.tolist())
    return lex, wcls, {'token_tuples': int(len(u)), 'words': int(W), 'entity_words': int((wcls == ENTITY).sum()),
                       'lower_words': int((wcls == LOWER).sum())}


# ---------------------------------------------------------------- stage B: df by source

def keys_of(x, lex_t, W, wcls_t, kinds_t):
    """ -> positions, codes, shape (ENTITY / LOWER / -1 mixed / -2 lower trigram) of every activated key of a (1, L) stream """
    import torch
    c, slots, ids = wk.ngram_codes(x, kinds_t, lex_t[0], lex_t[1], W, 0, hashed=True, return_slots=True)
    c, slots, ids = c[0], slots[0], ids[0]
    pos, col = torch.nonzero(c >= 0, as_tuple=True)
    n = col + 1
    j = slots[pos, col]
    cls = torch.stack([wcls_t[ids[(j - r).clamp_min(0)].clamp_min(0)] for r in range(3)], 1)       # (K, 3) last word first
    valid = torch.arange(3)[None, :] < n[:, None]
    all_ent = ((cls == ENTITY) | ~valid).all(1)
    all_low = ((cls == LOWER) | ~valid).all(1)
    shape = torch.where(all_ent, SHAPE_ENTITY, torch.where(all_low, torch.where(n <= 2, SHAPE_LOWER, -2), -1))
    return pos.numpy(), c[pos, col].numpy(), shape.numpy()


def _df(job):
    import torch
    torch.set_num_threads(1)
    lo, hi = job
    toks, base = _tokens(lo, hi)
    x = torch.as_tensor(toks)[None, :]
    pos, code, shape = keys_of(x, _G['lex_t'], _G['W'], _G['wcls_t'], _G['kinds_t'])
    doc_local = np.searchsorted(_G['offset'][lo:hi] - base, pos, side='right') - 1
    src = _G['source'][lo:hi][doc_local]
    is_text = src == TEXT
    out = {'occ_mixed': int((shape == -1).sum()), 'occ_lower3': int((shape == -2).sum())}
    sample = is_text & (((lo + doc_local) % 100) == 0)
    out['sample_mixed'] = np.unique(code[sample & (shape == -1)])
    out['sample_lower3'] = np.unique(code[sample & (shape == -2)])
    keep = shape >= 0
    if _G.get('occurrences'):                       # phase 4b (owner 16.10): occurrences of every key in the articles, not collapsed by document
        out['text_occ'] = tuple(np.unique(code[keep & is_text], return_counts=True))
    for name, m in (('text', keep & is_text), ('bio', keep & ~is_text)):
        d, c, s = doc_local[m], code[m], shape[m]
        order = np.lexsort((c, d))
        d, c, s = d[order], c[order], s[order]
        first = np.ones(len(c), dtype=bool)
        first[1:] = (c[1:] != c[:-1]) | (d[1:] != d[:-1])
        u, inv = np.unique(c[first], return_inverse=True)
        out[name] = (u, np.bincount(inv, minlength=len(u)).astype(np.int64))
        sh = np.zeros(len(u), dtype=np.int8)
        sh[inv] = s[first]
        out[name + '_shape'] = sh
    return out


def count_df(jobs, workers, log, occurrences=False):
    """ -> codes, df_text, df_bio, shape, extra; with occurrences -- also occ_text (occurrences in the text documents, aligned to codes) """
    _G['occurrences'] = occurrences
    tx, bi, shapes, occ_m, occ_l, smp_m, smp_l = [], [], [], 0, 0, [], []
    oc = []
    with mp.get_context('fork').Pool(workers) as pool:
        for k, r in enumerate(pool.imap_unordered(_df, jobs)):
            tx.append(r['text'])
            bi.append(r['bio'])
            if occurrences:
                oc.append(r['text_occ'])
            shapes.append((np.concatenate([r['text'][0], r['bio'][0]]), np.concatenate([r['text_shape'], r['bio_shape']])))
            occ_m += r['occ_mixed']
            occ_l += r['occ_lower3']
            smp_m.append(r['sample_mixed'])
            smp_l.append(r['sample_lower3'])
            if len(tx) >= 8:
                tx, bi = [merge_counts(tx)], [merge_counts(bi)]
                oc = [merge_counts(oc)] if occurrences else oc
                c = np.concatenate([s[0] for s in shapes])
                v = np.concatenate([s[1] for s in shapes])
                u, i = np.unique(c, return_index=True)
                shapes = [(u, v[i])]
            if (k + 1) % max(1, len(jobs) // 10) == 0:
                log(f'  df: {k + 1}/{len(jobs)} кусков')
    tx, bi = merge_counts(tx), merge_counts(bi)
    c = np.concatenate([s[0] for s in shapes])
    v = np.concatenate([s[1] for s in shapes])
    codes, i = np.unique(c, return_index=True)
    shape = v[i]
    df_text = np.zeros(len(codes), dtype=np.int64)
    df_bio = np.zeros(len(codes), dtype=np.int64)
    df_text[np.searchsorted(codes, tx[0])] = tx[1]
    df_bio[np.searchsorted(codes, bi[0])] = bi[1]
    if occurrences:
        oc = merge_counts(oc)
        occ_text = np.zeros(len(codes), dtype=np.int64)
        occ_text[np.searchsorted(codes, oc[0])] = oc[1]
    extra = {'mixed_occurrences': occ_m, 'lower3_occurrences': occ_l,
             'mixed_distinct_on_1pct_text_docs': int(len(np.unique(np.concatenate(smp_m)))) if smp_m else 0,
             'lower3_distinct_on_1pct_text_docs': int(len(np.unique(np.concatenate(smp_l)))) if smp_l else 0}
    if occurrences:
        return codes, df_text, df_bio, shape, extra, occ_text
    return codes, df_text, df_bio, shape, extra


# ---------------------------------------------------------------- classes, admission

def stand_codes(s, tok, lex, wcls, kinds):
    """ codes of the n-grams inside every name and inside every value of the stand (each followed by ' was' -- a word, so the
    last word's keys activate) """
    import torch
    follow = tok.encode(' was')
    lex_t = lex.tensors()
    W = len(lex)

    def codes_of(texts):
        out = []
        for i in range(0, len(texts), 4096):
            ids = []
            for t in texts[i:i + 4096]:
                ids += [0] + tok.encode(' ' + t) + follow
            x = torch.as_tensor(np.array(ids, dtype=np.int64))[None, :]
            c = wk.ngram_codes(x, torch.as_tensor(kinds), lex_t[0], lex_t[1], W, 0, hashed=True)[0]
            # the follow word's own keys activate after the document -- never; keys spanning into ' was' never activate
            out.append(c[c >= 0].numpy())
        return np.unique(np.concatenate(out)) if out else np.zeros(0, dtype=np.int64)
    names = codes_of([p.name for p in s.people])
    values = codes_of(sorted({p.values[a] for p in s.people for a in ATTRS}))
    return names, values


def admission(codes, df_text, df_bio, shape, n_text, n_bio, k_text, df_max=0.02, k_bio=2):
    return ((df_text <= df_max * max(n_text, 1)) & (df_bio <= df_max * max(n_bio, 1))
            & ((df_bio >= k_bio) | ((df_text >= k_text) & (df_text > 0))))


def key_classes(codes, df_text, df_bio, shape, names, values):
    cls = np.full(len(codes), -1, dtype=np.int8)
    is_name = np.isin(codes, names)
    is_value = np.isin(codes, values) & ~is_name
    cls[is_name] = 0
    cls[is_value] = 1
    other = ~is_name & ~is_value
    cls[other & (df_bio > 0) & (df_text == 0)] = 2
    cls[other & (df_text > 0) & (shape == SHAPE_ENTITY)] = 3
    cls[other & (df_text > 0) & (shape == SHAPE_LOWER)] = 4
    return cls


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('mix')
    ap.add_argument('--stand', required=True)
    ap.add_argument('--tokenizer', required=True)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--chunk-tokens', type=int, default=4_000_000)
    ap.add_argument('--max-rows', type=int, default=6_000_000)
    ap.add_argument('--k-text', type=int, default=None, help='fixed k_text (else the smallest of the grid with rows <= max-rows)')
    ap.add_argument('--k-bio', type=int, default=2, help='df_bioS >= k_bio (owner 17.10, stand of low exposures: 1 -- a deviation by decision)')
    a = ap.parse_args(argv)
    import torch
    t0 = time.time()
    log = lambda m: print(f'[{time.time() - t0:7.0f} с] {m}', flush=True)
    tok = P4Tokenizer(a.tokenizer)
    kinds = wk.token_kinds(tok.vocab, specials=(EOT,))
    d = np.load(os.path.join(a.mix, 'docs.npz'))
    mm = np.memmap(os.path.join(a.mix, 'train.bin'), dtype=np.uint16, mode='r')
    dec = _byte_decoder()
    tok_bytes = [b'' if v == EOT else bytes(dec[ch] for ch in tok.tk.id_to_token(i)) for i, v in enumerate(tok.vocab)]
    _G.update(mm=mm, offset=d['offset'], length=d['length'], source=d['source'], kinds_t=torch.as_tensor(kinds),
              tok_bytes=tok_bytes, cap=np.array([v.strip()[:1].isupper() for v in tok.vocab]),
              dig=np.array([v.strip()[:1].isdigit() for v in tok.vocab]),
              ends=np.array([bool(v.strip()) and v.strip()[-1] in '.?!' for v in tok.vocab]))
    jobs = chunk_ranges(d['length'], a.chunk_tokens)
    log(f'{len(d["length"])} документов, {len(jobs)} кусков')
    lex, wcls, frep = build_lexicon(jobs, a.workers, tok, log)
    log(f'лексикон: {json.dumps(frep)}')
    lex.save(os.path.join(a.mix, 'index_r1_lex.npz'), wcls=wcls)
    _G.update(lex_t=lex.tensors(), W=len(lex), wcls_t=torch.as_tensor(wcls.astype(np.int64)))
    codes, df_text, df_bio, shape, extra = count_df(jobs, a.workers, log)
    n_text = int((d['source'] == TEXT).sum())
    n_bio = int((d['source'] != TEXT).sum())
    log(f'df: {len(codes)} ключей формы (сущностные n ≤ 3, строчные n ≤ 2); документов текст {n_text}, bioS {n_bio}')
    s = Stand(a.stand)
    names, values = stand_codes(s, tok, lex, wcls, kinds)
    kcls = key_classes(codes, df_text, df_bio, shape, names, values)
    table = []
    for k in K_GRID:
        ok = admission(codes, df_text, df_bio, shape, n_text, n_bio, k, k_bio=a.k_bio)
        table.append({'k_text': k, 'rows': int(ok.sum()),
                      **{CLASS_NAMES[c]: int((ok & (kcls == c)).sum()) for c in range(len(CLASS_NAMES))},
                      'both_sources': int((ok & (df_text > 0) & (df_bio > 0)).sum())})
    k_text = a.k_text or next((r['k_text'] for r in table if r['rows'] <= a.max_rows), K_GRID[-1])
    ok = admission(codes, df_text, df_bio, shape, n_text, n_bio, k_text, k_bio=a.k_bio)
    by_class = {}
    for c, nm in enumerate(CLASS_NAMES):
        m = kcls == c
        by_class[nm] = {'keys': int(m.sum()), 'admitted': int((m & ok).sum()),
                        'below_k_min': int((m & ~ok & (df_bio < a.k_bio) & (df_text < k_text)).sum()),
                        'above_df_max_text': int((m & (df_text > 0.02 * n_text)).sum()),
                        'above_df_max_bio': int((m & (df_bio > 0.02 * n_bio)).sum())}
    np.savez(os.path.join(a.mix, 'index_r1.npz'), codes=codes[ok], df_text=df_text[ok], df_bio=df_bio[ok], shape=shape[ok],
             key_class=kcls[ok], kinds=kinds, k_text=k_text, n_text=n_text, n_bio=n_bio)
    np.savez(os.path.join(a.mix, 'index_r1_all.npz'), codes=codes, df_text=df_text, df_bio=df_bio, shape=shape, key_class=kcls)
    info = {'mix': os.path.basename(os.path.normpath(a.mix)), 'lexicon': frep, 'n_docs_text': n_text, 'n_docs_bio': n_bio,
            'keys_counted': int(len(codes)), 'k_bio': a.k_bio, 'df_max': 0.02, 'k_text': k_text, 'rows': int(ok.sum()),
            'max_rows': a.max_rows, 'admission_table': table, 'classes': by_class, 'name_codes': int(len(names)),
            'value_codes': int(len(values)), **extra, 'seconds': round(time.time() - t0, 1)}
    json.dump(info, open(os.path.join(a.mix, 'index_r1.json'), 'w'), indent=1)
    log(json.dumps(info, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
