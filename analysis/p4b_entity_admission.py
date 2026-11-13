"""
Phase 4b (owner 11.11): the admission of the ENTITY-shaped keys of the 4b index at a lower df threshold -- a count over the articles, no GPU,
one thread. The built index keeps the admitted keys only, so the df of every entity-shaped key is counted again
by the machinery of the index (data/phase4/index.keys_of: R1 keys, activation on the token after the last word; df -- documents of the
articles, source TEXT; QA documents are not counted, as in the index).

    variants   'current' -- the index as built (index_r1.npz: multi-word entity keys by occurrences >= m_ent, every other key df >= k_other);
               'k=4/3/2/1' -- every entity-shaped key (any n) admitted at k <= df <= 0.02 · articles, every other key as in the index
    bytes      per row at d: bf16 rows 2·d; 8-bit Adam 2·d + 8·⌈d/256⌉ + 4; AdaGrad 8bit d + 4·⌈d/256⌉ + 4 (memory_bus)
    entities   test / QA entities (split.json) by the bucket of max N_fact over the attested attributes (1 / 2-3 / 4+; analysis/p4b_tables):
               the share with the row of the full label (facts.norm_words -> index.form_codes, as p4b_tables.label_rows) and with a row of
               any word n-gram (n <= 3, contiguous) of the label; labels longer than 3 words or with a word outside the lexicon -- no key
    oracle     (owner 11.11; an upper bound) the current index + a row for the full label of every test / QA entity without one -- the stand's
               list of entities used for the admission
    gainers    entities whose full label has a row at a lower k or at the oracle admission but not in the current index: the df of the full
               label in the articles (any key shape) and the positions the
               key keeps active in its documents -- the union over its activations of [p, p + W) clipped to the document, W = 128, summed
               over the documents holding the key

    python analysis/p4b_entity_admission.py $D/phase4b --out $KNOWBITS_OUT_ROOT/out/p4b_entity_admission.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

W_READ = 128
KS = (4, 3, 2, 1)
GROUPS = (('1', ('1',)), ('2-3', ('2-3',)), ('4+', ('4-10', '11-30', '31-100', '>100')))


def bytes_per_row(d):
    nb = math.ceil(d / 256)
    return {'rows_bf16': 2 * d, 'adam8bit': 2 * d + 8 * nb + 4, 'adagrad8bit': d + 4 * nb + 4}


def covered(pos, length, w=W_READ):
    """ the positions of a document of `length` inside the union of [p, p + w) over the activations `pos` """
    if not len(pos):
        return 0
    p = np.sort(np.asarray(pos, dtype=np.int64))
    end = np.minimum(p + w, length)
    tot, cur_a, cur_b = 0, int(p[0]), int(end[0])
    for a, b in zip(p[1:].tolist(), end[1:].tolist()):
        if a <= cur_b:
            cur_b = max(cur_b, b)
        else:
            tot += cur_b - cur_a
            cur_a, cur_b = a, b
    return tot + cur_b - cur_a


def count_entity_df(jobs, targets, log):
    """ one thread: -> (codes, df, n_words) of every entity-shaped key over the articles; {target code: [(doc, pos), ...]} """
    import torch
    from data.phase4 import index as p4
    from textindex import merge_counts
    torch.set_num_threads(1)
    G = p4._G
    acc, nw = [], {}
    hits, qa_docs, tshape = {}, {}, {}
    tarr = np.fromiter(targets, dtype=np.int64) if targets else np.zeros(0, dtype=np.int64)
    tarr.sort()
    for k, (lo, hi) in enumerate(jobs):
        toks, base = p4._tokens(lo, hi)
        x = torch.as_tensor(toks)[None, :]
        pos, code, shape = p4.keys_of(x, G['lex_t'], G['W'], G['wcls_t'], G['kinds_t'])
        doc_local = np.searchsorted(G['offset'][lo:hi] - base, pos, side='right') - 1
        art = G['source'][lo:hi][doc_local] == p4.TEXT
        if len(tarr):                                # the stand's full labels -- any shape (a label with a lower-case word is a MIXED key)
            ta = np.isin(code, tarr)
            t = art & ta
            for cc, dd, pp in zip(code[t].tolist(), (lo + doc_local[t]).tolist(), pos[t].tolist()):
                hits.setdefault(cc, []).append((dd, base + pp - int(G['offset'][dd])))
            for cc, dd in zip(code[ta & ~art].tolist(), (lo + doc_local[ta & ~art]).tolist()):     # the QA documents (record, subgroup iv)
                qa_docs.setdefault(cc, set()).add(dd)
            for cc, sh in zip(code[ta].tolist(), shape[ta].tolist()):
                tshape.setdefault(cc, sh)
        m = art & (shape == p4.SHAPE_ENTITY)
        dl, c, p = doc_local[m], code[m], pos[m]
        order = np.lexsort((c, dl))
        dl, c, p = dl[order], c[order], p[order]
        first = np.ones(len(c), dtype=bool)
        first[1:] = (c[1:] != c[:-1]) | (dl[1:] != dl[:-1])
        u, inv = np.unique(c[first], return_inverse=True)
        acc.append((u, np.bincount(inv, minlength=len(u)).astype(np.int64)))
        if len(acc) >= 8:
            acc = [merge_counts(acc)]
        if (k + 1) % max(1, len(jobs) // 20) == 0:
            log(f'  df: {k + 1}/{len(jobs)} кусков')
    codes, df = merge_counts(acc) if acc else (np.zeros(0, np.int64), np.zeros(0, np.int64))
    import wordkeys as wk
    n = (codes & ((1 << wk.LEN_BITS) - 1)).astype(np.int64)
    return codes, df, n, hits, {c: len(v) for c, v in qa_docs.items()}, tshape


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('build')
    ap.add_argument('--out', required=True)
    ap.add_argument('--d', type=int, default=960)
    ap.add_argument('--chunk-tokens', type=int, default=4_000_000)
    ap.add_argument('--per-entity', default='', help='owner 11.11 (M-rec-wiki-oracle): also a json per test / QA entity -- the code of the full label, '
                                                     'in the index or not, df in the articles and in the QA documents, the key shape')
    a = ap.parse_args(argv)
    import torch
    import wordkeys as wk
    from data.phase4 import index as p4
    from data.phase4.tokenizer import EOT, P4Tokenizer
    from data.phase4b import facts, index as ix4b
    from data.phase4b.counts import bucket
    from data.phase4b.wikidata import ATTRS_4B
    t0 = time.time()
    log = lambda m: print(f'[{time.time() - t0:7.0f} с] {m}', flush=True)                     # noqa: E731
    mix = os.path.join(a.build, 'mix')
    tok = P4Tokenizer(os.path.join(a.build, 'tokenizer_16k.json'))
    kinds = wk.token_kinds(tok.vocab, specials=(EOT,))
    d = np.load(os.path.join(mix, 'docs.npz'))
    mm = np.memmap(os.path.join(mix, 'train.bin'), dtype=np.uint16, mode='r')
    lz = np.load(os.path.join(mix, 'index_r1_lex.npz'), allow_pickle=True)
    lex = wk.Lexicon.load(os.path.join(mix, 'index_r1_lex.npz'))
    p4._G.update(mm=mm, offset=d['offset'], length=d['length'], source=d['source'], kinds_t=torch.as_tensor(kinds),
                 lex_t=lex.tensors(), W=len(lex), wcls_t=torch.as_tensor(lz['wcls'].astype(np.int64)))
    z = np.load(os.path.join(mix, 'index_r1.npz'))
    info = json.load(open(os.path.join(mix, 'index_r1.json')))
    n_art = int((d['source'] == p4.TEXT).sum())
    df_max = 0.02 * n_art
    fm = pickle.load(open(os.path.join(a.build, 'forms.pkl'), 'rb'))
    cnt = pickle.load(open(os.path.join(a.build, 'counts.pkl'), 'rb'))
    sp = json.load(open(os.path.join(a.build, 'split.json')))
    pops = {'test': list(sp['test']), 'qa': list(sp['qa'])}
    words = {e: facts.norm_words(fm['labels'][e]) for es in pops.values() for e in es}
    subs = {e: {w[i:j] for i in range(len(w)) for j in range(i + 1, min(len(w), i + wk.NMAX) + 1)} for e, w in words.items()}
    codes_of = ix4b.form_codes(set(words.values()) | set().union(*subs.values()), lex)
    full = {e: codes_of.get(w) if len(w) <= wk.NMAX else None for e, w in words.items()}
    sub_codes = {e: [codes_of[s] for s in ss if s in codes_of] for e, ss in subs.items()}
    targets = {c for c in full.values() if c is not None}
    log(f'сущностей test {len(pops["test"])}, QA {len(pops["qa"])}; меток с кодом {len(targets)}')
    jobs = p4.chunk_ranges(d['length'], a.chunk_tokens)
    codes, df, nwords, hits, qa_df, tshape = count_entity_df(jobs, targets, log)
    log(f'сущностных ключей: {len(codes)}')
    # the check against the built index: the df of every admitted entity-shaped key -- the same count
    zc, zs, zdf = z['codes'], z['shape'], z['df_text']
    ze = zs == p4.SHAPE_ENTITY
    i = np.searchsorted(codes, zc[ze])
    found = (i < len(codes)) & (codes[np.minimum(i, len(codes) - 1)] == zc[ze])
    check = {'index_entity_rows': int(ze.sum()), 'found': int(found.sum()),
             'df_equal': int((df[np.minimum(i, len(codes) - 1)][found] == zdf[ze][found]).sum())}
    lower_rows = int((zs != p4.SHAPE_ENTITY).sum())
    bpr = bytes_per_row(a.d)
    in_range = df <= df_max

    def gb(rows):
        return {'rows': int(rows), 'table_GB': rows * bpr['rows_bf16'] / 1e9,
                'with_adam8bit_GB': rows * (bpr['rows_bf16'] + bpr['adam8bit']) / 1e9,
                'with_adagrad8bit_GB': rows * (bpr['rows_bf16'] + bpr['adagrad8bit']) / 1e9}
    res = {'build': a.build, 'n_articles': n_art, 'df_max': df_max, 'index': {k: info.get(k) for k in ('rule', 'm_ent', 'k_ent', 'k_other', 'rows', 'by_class')},
           'check_vs_index': check, 'bytes_per_row': bpr, 'd': a.d, 'W': W_READ}
    res['entity_keys_df'] = {str(v): {'all': int(((df == v)).sum()), 'one_word': int(((df == v) & (nwords == 1)).sum()),
                                      'multi_word': int(((df == v) & (nwords >= 2)).sum())} for v in (1, 2, 3)}
    res['entity_keys_total'] = int(len(codes))
    res['variants'] = {'current': gb(len(zc)) | {'entity_rows': int(ze.sum()), 'other_rows': lower_rows}}
    for k in KS:
        er = int(((df >= k) & in_range).sum())
        res['variants'][f'k={k}'] = gb(lower_rows + er) | {'entity_rows': er, 'other_rows': lower_rows}
    # admitted at a variant: an entity-shaped key by its df; any other key -- as in the index
    zset_sorted = zc

    def in_index(c):
        j = int(np.searchsorted(zset_sorted, c))
        return j < len(zset_sorted) and zset_sorted[j] == c

    def df_of(c):
        j = int(np.searchsorted(codes, c))
        return int(df[j]) if j < len(codes) and codes[j] == c else 0

    oracle = {c for c in full.values() if c is not None and not in_index(c)}   # owner 11.11: the stand's list used for the admission (oracle)

    def admitted(c, var):
        if var == 'current':
            return in_index(c)
        if var == 'oracle':
            return in_index(c) or c in oracle
        f = df_of(c)
        if f > 0:
            return int(var[2:]) <= f <= df_max
        return in_index(c)
    VARS = ['current'] + [f'k={k}' for k in KS] + ['oracle']
    art_df = {c: len({dd for dd, _ in hits.get(c, [])}) for c in oracle}
    res['variants']['oracle'] = gb(len(zc) + len(oracle)) | {'added_rows': len(oracle), 'added_rows_df_ge1': sum(1 for c in oracle if art_df[c] > 0),
                                                             'note': 'oracle -- an upper bound: the full labels of the stand test + QA entities without a row in the current index'}
    nfact = cnt.n_fact
    scored = fm['scored']

    def grp(e):
        vals = [nfact.get((e, at), 0) for at in ATTRS_4B if scored.get(e, {}).get(at) is not None]
        b = bucket(max(vals)) if vals else None
        return next((g for g, bs in GROUPS if b in bs), None)
    res['coverage'] = {}
    gain = {}
    for pn, es in pops.items():
        out = {}
        for g, _ in GROUPS:
            out[g] = {'n': 0, 'no_key': 0, 'full_row': {v: 0 for v in VARS}, 'any_ngram_row': {v: 0 for v in VARS}}
        for e in es:
            g = grp(e)
            if g is None:
                continue
            cell = out[g]
            cell['n'] += 1
            fc = full[e]
            if fc is None:
                cell['no_key'] += 1
            for v in VARS:
                if fc is not None and admitted(fc, v):
                    cell['full_row'][v] += 1
                if any(admitted(c, v) for c in sub_codes[e]):
                    cell['any_ngram_row'][v] += 1
            if fc is not None and not in_index(fc):
                low = next((k for k in KS[1:] if admitted(fc, f'k={k}')), None)
                gain[e] = (pn, g, fc, f'k={low}' if low else 'oracle')
        for g in out:
            n = max(1, out[g]['n'])
            out[g]['full_row_share'] = {v: out[g]['full_row'][v] / n for v in VARS}
            out[g]['any_ngram_row_share'] = {v: out[g]['any_ngram_row'][v] / n for v in VARS}
        res['coverage'][pn] = out
    lengths = d['length']
    rows = []
    for e, (pn, g, fc, via) in gain.items():
        by_doc = {}
        for dd, pp in hits.get(fc, []):
            by_doc.setdefault(dd, []).append(pp)
        rows.append({'entity': e, 'pop': pn, 'group': g, 'via': via, 'df': len(by_doc), 'docs': len(by_doc),
                     'active_positions': sum(covered(ps, int(lengths[dd])) for dd, ps in by_doc.items())})

    def summ(rs):
        if not rs:
            return {'n': 0}
        ap_ = np.array([r['active_positions'] for r in rs])
        return {'n': len(rs), 'df': {str(k): v for k, v in sorted(Counter(min(r['df'], 4) for r in rs).items())}, 'df_note': '4 = 4 or more',
                'active_positions_median': float(np.median(ap_)), 'q25': float(np.percentile(ap_, 25)), 'q75': float(np.percentile(ap_, 75)),
                'mean': float(ap_.mean())}
    res['gainers'] = {'all': summ(rows), 'by_df': {str(v): summ([r for r in rows if min(r['df'], 4) == v]) for v in (0, 1, 2, 3, 4)},
                      'lowered_threshold': summ([r for r in rows if r['via'] != 'oracle']), 'oracle_only': summ([r for r in rows if r['via'] == 'oracle']),
                      'by_via': {v: summ([r for r in rows if r['via'] == v]) for v in ('k=3', 'k=2', 'k=1', 'oracle')},
                      'by_pop': {pn: summ([r for r in rows if r['pop'] == pn]) for pn in pops},
                      'by_group': {g: summ([r for r in rows if r['group'] == g]) for g, _ in GROUPS},
                      'relative_to': 'the current index (index_r1.npz)'}
    if a.per_entity:                                 # one record per entity of the split; code None -- no key (> 3 words / a word outside the lexicon)
        per = {}
        for pn, es in pops.items():
            for e in es:
                fc = full[e]
                per[e] = {'pop': pn, 'code': fc, 'in_index': bool(fc is not None and in_index(fc)),
                          'df_art': len({dd for dd, _ in hits.get(fc, [])}) if fc is not None else 0, 'df_qa': int(qa_df.get(fc, 0)) if fc is not None else 0,
                          'shape': int(tshape[fc]) if fc is not None and fc in tshape else None, 'n_words': len(words[e])}
        json.dump({'build': a.build, 'shape_codes': {'0': 'ENTITY', '1': 'LOWER', '-1': 'MIXED', '-2': 'LOWER3'}, 'entities': per}, open(a.per_entity, 'w'))
    res['seconds'] = round(time.time() - t0, 1)
    json.dump(res, open(a.out, 'w'), indent=1)
    log(json.dumps({k: res[k] for k in ('check_vs_index', 'entity_keys_df', 'variants')}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
