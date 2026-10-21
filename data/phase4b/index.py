"""
Phase 4b (the PHASE4B notes (not in this repository) section 1.3; the owner's admission rule 15.10): the R1 index of the 4b stream -- the lexicon, df, the admission
and the classes, with the phase-4a machinery (data/phase4/index.py: lexicon, true-casing, df by source) and a 4b admission:

    df         ONLY over the articles (docs.npz source TEXT); the QA documents (source QUESTION) are not counted -- they read rows admitted by
               the articles and admit no keys of their own (owner 15.10)
    admission  df <= 0.02 · articles for every key; keys of the ENTITY shape with n >= 2 words (multi-word, capitalized by true-casing) --
               df >= k_ent (1); every other key -- df >= k_other (4). No external knowledge: the same admission for M-std and M-std-al.
               Owner 16.10 21:38 (both former rules -- errors of the owner: the 6M limit was computed for d = 1856, and df >= 1 for the
               entity keys admitted every capitalized pair seen once -- 17M rows): multi-word ENTITY keys -- OCCURRENCES in the articles
               >= m_ent (2), in one document or several; every other key -- df >= k_other (4); the limit 12M rows (d = 960: 3.84 KB a row).
               Steps until it fits: (2, 4) -> (2, 8) -> (2, 16) -> (2, 32) -> (3, 32); the table of steps (rows, entity rows, stand labels
               losing their full-label row) is recorded
    classes    (record) 0 names -- forms (<= 3 words) of the stand's entities; 1 values -- forms of the scored values; 3 entity text; 4 lower

    python data/phase4b/index.py $D/phase4b/mix --tokenizer $D/phase4b/tokenizer_16k.json --forms $D/phase4b/forms.json --workers 24
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import wordkeys as wk                                                            # noqa: E402
from data.phase4 import index as p4                                               # noqa: E402

TEXT = 0
MAX_ROWS = 12_000_000                          # owner 16.10 21:38: d = 960 -- 3.84 KB a row (bf16 + 8-bit Adam), ≈ 12M rows in 48 GB
STEPS = ((2, 4), (2, 8), (2, 16), (2, 32), (3, 32))      # (occurrences of a multi-word entity key, df of every other key)


def admission(codes, df, shape, n_docs, k_ent=1, k_other=4, df_max=0.02, occ=None):
    """ df <= df_max · articles for every key; multi-word ENTITY keys -- df >= k_ent, or with `occ` (owner 16.10 21:38) occurrences >= k_ent;
    every other key -- df >= k_other """
    n = codes & ((1 << wk.LEN_BITS) - 1)
    ent_multi = (shape == p4.SHAPE_ENTITY) & (n >= 2)
    ent_ok = (occ if occ is not None else df) >= k_ent
    return (df > 0) & (df <= df_max * n_docs) & np.where(ent_multi, ent_ok, df >= k_other)


CLASS_NAMES = ((0, 'names'), (1, 'values'), (3, 'entity_text'), (4, 'lower'), (-1, 'other'))


def choose_admission(codes, df, occ, shape, n_docs, kcls, ent_multi, label_codes=(), max_rows=None, steps=STEPS):
    """ the owner's rule of 16.10 21:38: the first step (m_ent, k_other) of `steps` with rows <= max_rows (none -- the last step).
    label_codes -- the full-label code of every stand entity whose label occurs in the articles (one per entity, repeats kept). -> (m_ent, k_other, admitted mask, tried) """
    max_rows = MAX_ROWS if max_rows is None else max_rows
    lab = np.asarray(label_codes, dtype=np.int64)
    tried = []
    for m, ko in steps:
        ok = admission(codes, df, shape, n_docs, k_ent=m, k_other=ko, occ=occ)
        adm = codes[ok]
        lost = int(len(lab) - np.isin(lab, adm).sum()) if len(lab) else 0
        tried.append({'m_ent': m, 'k_other': ko, 'rows': int(ok.sum()), 'entity_multi_rows': int((ok & ent_multi).sum()),
                      'labels_losing_row': lost, 'by_class': {nm: int((ok & (kcls == c)).sum()) for c, nm in CLASS_NAMES}})
        if ok.sum() <= max_rows:
            return m, ko, ok, tried
    return m, ko, ok, tried


def form_codes(forms, lex):
    """ word tuples (normalized, <= NMAX words) -> hashed R1 codes; tuples with a word outside the lexicon are skipped """
    import torch
    sid = getattr(lex, '_sid', None)
    if sid is None:                     # once per lexicon: alias_remap calls this per entity (363 768 x 5M strings -- hours, 16.10)
        sid = lex._sid = {s: i for i, s in enumerate(lex.strings)}
    out = {}
    for f in forms:
        f = tuple(f)
        if not 1 <= len(f) <= wk.NMAX or any(w not in sid for w in f):
            continue
        out[f] = int(wk.hash_code([torch.tensor(sid[w]) for w in f], len(f)))
    return out


def classes(codes, df, shape, name_codes, value_codes):
    cls = np.full(len(codes), -1, dtype=np.int8)
    is_name = np.isin(codes, np.fromiter(name_codes, dtype=np.int64))
    is_value = np.isin(codes, np.fromiter(value_codes, dtype=np.int64)) & ~is_name
    cls[is_name] = 0
    cls[is_value] = 1
    other = ~is_name & ~is_value
    cls[other & (shape == p4.SHAPE_ENTITY)] = 3
    cls[other & (shape == p4.SHAPE_LOWER)] = 4
    return cls


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('mix')
    ap.add_argument('--tokenizer', required=True)
    ap.add_argument('--forms', required=True, help='json: {"labels": {entity: [words]}, "names": [[words]...], "values": [[words]...]}')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--chunk-tokens', type=int, default=4_000_000)
    a = ap.parse_args(argv)
    import torch
    from data.phase4.tokenizer import EOT, P4Tokenizer, _byte_decoder
    t0 = time.time()
    log = lambda m: print(f'[{time.time() - t0:7.0f} с] {m}', flush=True)                     # noqa: E731
    tok = P4Tokenizer(a.tokenizer)
    kinds = wk.token_kinds(tok.vocab, specials=(EOT,))
    d = np.load(os.path.join(a.mix, 'docs.npz'))
    mm = np.memmap(os.path.join(a.mix, 'train.bin'), dtype=np.uint16, mode='r')
    dec = _byte_decoder()
    tok_bytes = [b'' if v == EOT else bytes(dec[ch] for ch in tok.tk.id_to_token(i)) for i, v in enumerate(tok.vocab)]
    p4._G.update(mm=mm, offset=d['offset'], length=d['length'], source=d['source'], kinds_t=torch.as_tensor(kinds),
                 tok_bytes=tok_bytes, cap=np.array([v.strip()[:1].isupper() for v in tok.vocab]),
                 dig=np.array([v.strip()[:1].isdigit() for v in tok.vocab]),
                 ends=np.array([bool(v.strip()) and v.strip()[-1] in '.?!' for v in tok.vocab]))
    jobs = p4.chunk_ranges(d['length'], a.chunk_tokens)
    lex, wcls, frep = p4.build_lexicon(jobs, a.workers, tok, log)
    lex.save(os.path.join(a.mix, 'index_r1_lex.npz'), wcls=wcls)
    p4._G.update(lex_t=lex.tensors(), W=len(lex), wcls_t=torch.as_tensor(wcls.astype(np.int64)))
    codes, df, df_qa, shape, extra, occ = p4.count_df(jobs, a.workers, log, occurrences=True)   # 'text' = articles; 'bio' = QA (record)
    n_docs = int((d['source'] == TEXT).sum())
    fj = json.load(open(a.forms))
    names = form_codes(fj['names'], lex)
    values = form_codes(fj['values'], lex)
    labels = {e: tuple(w) for e, w in fj['labels'].items()}
    full = form_codes([w for w in labels.values() if len(w) <= wk.NMAX], lex)
    kcls = classes(codes, df, shape, names.values(), values.values())
    n = codes & 3
    ent_multi = (shape == p4.SHAPE_ENTITY) & (n >= 2)
    lc = np.array([full[w] for w in labels.values() if w in full], dtype=np.int64)          # one per stand entity with a codable label
    label_codes = lc[np.isin(lc, codes[df > 0])]                                            # ... whose full-label key occurs in the articles
    m_ent, k_other, ok, tried = choose_admission(codes, df, occ, shape, n_docs, kcls, ent_multi, label_codes)
    correction = None
    adm = set(codes[ok].tolist())
    info = {'mix': os.path.basename(os.path.normpath(a.mix)), 'lexicon': frep, 'n_articles': n_docs,
            'n_qa_docs': int((d['source'] != TEXT).sum()), 'keys_counted': int(len(codes)), 'df_max': 0.02, 'max_rows': MAX_ROWS, 'rule': 'occurrences',
            'm_ent': m_ent, 'k_ent': None, 'k_other': k_other, 'rows': int(ok.sum()), 'tried': tried, 'correction': correction,
            'labels_in_articles': int(len(label_codes)),
            'entity_multi_rows': int((ok & ent_multi).sum()), 'entity_multi_rows_df1': int((ok & ent_multi & (df == 1)).sum()),
            'by_class': {nm: int((ok & (kcls == c)).sum()) for c, nm in CLASS_NAMES},
            'labels': len(labels), 'labels_over_3_words': sum(1 for w in labels.values() if len(w) > wk.NMAX),
            'labels_with_full_row': sum(1 for w in labels.values() if w in full and full[w] in adm),
            **extra, 'seconds': round(time.time() - t0, 1)}
    np.savez(os.path.join(a.mix, 'index_r1.npz'), codes=codes[ok], df_text=df[ok], df_bio=df_qa[ok], occ_text=occ[ok], shape=shape[ok],
             key_class=kcls[ok],
             kinds=kinds, k_text=k_other, n_text=n_docs, n_bio=info['n_qa_docs'])
    json.dump(info, open(os.path.join(a.mix, 'index_r1.json'), 'w'), indent=1)
    log(json.dumps(info, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())


def alias_remap(codes, lex, stand_forms, hubs, labels):
    """ the oracle alias table of M-std-al (spec 1.4; owner 15.10: hub forms stay ordinary R1 keys): for every stand entity, the admitted
    rows of its unambiguous forms (<= 3 words) are read as ONE canonical row -- the row of the label if admitted, else the smallest.
    codes -- the admitted codes (sorted); stand_forms {entity: [forms]}; hubs {form: [...]}; labels {entity: label tuple}.
    -> (remap (n_rows,), stats) """
    remap = np.arange(len(codes), dtype=np.int64)
    n_ent = n_merged = n_forms = 0
    for e, fs in stand_forms.items():
        fc = form_codes([f for f in fs if f not in hubs], lex)
        rows = {}
        for f, c in fc.items():
            i = int(np.searchsorted(codes, c))
            if i < len(codes) and codes[i] == c:
                rows[f] = i
        if not rows:
            continue
        n_ent += 1
        lab = tuple(labels.get(e, ()))
        canon = rows.get(lab, min(rows.values()))
        for f, r in rows.items():
            n_forms += 1
            if r != canon and remap[r] == r:
                remap[r] = canon
                n_merged += 1
    return remap, {'entities_with_rows': n_ent, 'admitted_forms': n_forms, 'rows_merged': n_merged}
