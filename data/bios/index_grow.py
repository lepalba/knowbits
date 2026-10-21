"""
Step 5 (the INDEX notes (not in this repository) section 5): the index grows -- the keys of the new people by THE SAME ADMISSION as the
old index (section 1.1 with the owner's form rule of 08.10), over the grown corpus:

    df      -- of every key over the documents of the training streams, old (index_s<seed>_df.npz of the old stand,
               counted by data/bios/index_build.py) plus new (epochs 0..E-1 of the new stand's stream, counted here
               the same way, `index_build.count_df`); n_docs -- the sum
    admit   -- k_min <= df <= df_max · n_docs and form homogeneity with the token classes of the OLD stand
               (form_s1.npz: the tokenizer and the reader are the old ones)
    rows    -- the old index keeps every row (a row of an old key is never dropped or moved in meaning, even if the
               grown df would now reject it -- counted); a newly admitted key gets a new row. Row ids are the ranks of
               the codes in the grown sorted array, so an old row MOVES to a new id: `old_pos` maps old row -> grown row.

    python data/bios/index_grow.py $D/bios/N80000_s1 $D/bios/N80000_s1_acc20k_p2 --seed 1 --epochs 3600 --workers 8

Writes <new>/index_acc_s<seed>.npz (codes, df, row_class, is_new, old_pos, the Index fields) and .json (sizes, the
classes of the new keys, new rows per new person, new keys that occur in the OLD documents -- they would become
candidates in old documents --, candidates per position on the new stream).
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

from data.bios.index_build import CLASSES, _ngrams, candidate_stats, class_sets, classify, count_df  # noqa: E402
from data.bios.loader import BiosData                                                          # noqa: E402
from textindex import Index, admit, form_classes, form_homogeneous, merge_counts, pack, unpack   # noqa: E402


def grow(old_codes, old_df, old_n_docs, new_codes, new_df, new_n_docs, index_codes, token_class, vocab,
         k_min=2, df_max=0.02):
    """ -> dict: grown codes (sorted), is_new, old_pos, combined df of the grown codes, and the bookkeeping """
    codes, df = merge_counts([(np.asarray(old_codes), np.asarray(old_df)), (np.asarray(new_codes), np.asarray(new_df))])
    n_docs = int(old_n_docs) + int(new_n_docs)
    ok = admit(codes, df, n_docs, k_min, df_max) & form_homogeneous(codes, token_class, vocab)
    admitted = codes[ok]
    index_codes = np.asarray(index_codes, dtype=np.int64)
    added = np.setdiff1d(admitted, index_codes, assume_unique=True)
    grown = np.union1d(index_codes, added)
    old_pos = np.searchsorted(grown, index_codes)
    assert (grown[old_pos] == index_codes).all()
    is_new = np.ones(len(grown), dtype=bool)
    is_new[old_pos] = False
    at = np.searchsorted(codes, grown)
    assert (codes[at] == grown).all(), 'every row key has a df'
    return {'codes': grown, 'is_new': is_new, 'old_pos': old_pos, 'df': df[at], 'n_docs': n_docs,
            'added': added, 'old_not_readmitted': int((~np.isin(index_codes, admitted, assume_unique=True)).sum()),
            'added_in_old_docs': added[np.isin(added, np.asarray(old_codes))]}


def new_rows_per_person(data, added):
    """ per new person: how many of their name n-grams got a NEW row """
    V = data.vocab_size
    s = set(np.asarray(added).tolist())
    return np.array([sum(pack(ng, V) in s for ng in {ng for _, _, ng in _ngrams(ids.tolist())})
                     for ids in data.name_ids])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('old_stand')
    ap.add_argument('new_stand')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--epochs', type=int, required=True)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--old-index', default='index_s1.npz')
    ap.add_argument('--form-stats', default='form_s1.npz')
    ap.add_argument('--counts', default=None, help='reuse the new df (npz) of an earlier run')
    a = ap.parse_args(argv)
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:7.0f} с] {s}", flush=True)
    data = BiosData(a.new_stand)
    old_index = np.load(os.path.join(a.old_stand, a.old_index))
    old_df = np.load(os.path.join(a.old_stand, os.path.splitext(a.old_index)[0] + '_df.npz'))
    k_min, df_max = int(old_index['k_min']), float(old_index['df_max'])
    assert bool(old_index['form']), 'the old index was built with the form rule'
    stem = os.path.join(a.new_stand, f'index_acc_s{a.seed}')
    if a.counts:
        z = np.load(a.counts)
        nc, nd, nn = z['codes'], z['df'], int(z['n_docs'])
    else:
        nc, nd, nn = count_df(data, a.seed, a.epochs, workers=a.workers, log=log)
        np.savez(stem + '_df.npz', codes=nc, df=nd, n_docs=nn, epochs=a.epochs, seed=a.seed)
    log(f"df нового потока: {len(nc):,} ключей, {nn:,} документов; старого: {len(old_df['codes']):,}, "
        f"{int(old_df['n_docs']):,}")
    f = np.load(os.path.join(a.old_stand, a.form_stats))
    tcls, _ = form_classes(data.tok.vocab, f['tot'], f['start'], f['pair_codes'], f['pair_counts'])
    g = grow(old_df['codes'], old_df['df'], old_df['n_docs'], nc, nd, nn, old_index['codes'], tcls,
             data.vocab_size, k_min, df_max)
    cls_new, amb_new = classify(g['added'], class_sets(data))
    row_class = np.empty(len(g['codes']), dtype=np.int8)
    row_class[g['old_pos']] = old_index['row_class']
    row_class[g['is_new']] = cls_new
    index = Index(g['codes'], g['df'], data.vocab_size, data.eot, g['n_docs'], k_min, df_max)
    index.save(stem + '.npz', row_class=row_class, is_new=g['is_new'], old_pos=g['old_pos'],
               epochs=a.epochs, seed=a.seed, form=True, old_rows=len(old_index['codes']))
    per = new_rows_per_person(data, g['added'])
    cand = candidate_stats(data, index, a.seed)
    tok = data.tok
    meta = {'old_stand': os.path.basename(os.path.normpath(a.old_stand)),
            'new_stand': os.path.basename(os.path.normpath(a.new_stand)),
            'seed': a.seed, 'epochs': a.epochs, 'k_min': k_min, 'df_max': df_max,
            'n_docs_old': int(old_df['n_docs']), 'n_docs_new': nn, 'n_docs': g['n_docs'],
            'rows_old': int(len(old_index['codes'])), 'rows_new': int(g['is_new'].sum()), 'rows': int(len(g['codes'])),
            'old_not_readmitted': g['old_not_readmitted'],
            'new_classes': {c: int((cls_new == k).sum()) for k, c in enumerate(CLASSES)},
            'new_ambiguous': int(amb_new.sum()),
            'new_rows_per_person': {'mean': float(per.mean()), 'min': int(per.min()), 'zero': int((per == 0).sum()),
                                    'hist': np.bincount(per).tolist()},
            'added_in_old_docs': {'count': int(len(g['added_in_old_docs'])),
                                  'keys': [''.join(tok.vocab[t] for t in unpack(c, data.vocab_size))
                                           for c in g['added_in_old_docs'][:50]]},
            'candidates': cand, 'seconds': round(time.time() - t0, 1)}
    with open(stem + '.json', 'w') as fo:
        json.dump(meta, fo, indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in meta.items() if k != 'candidates'}, ensure_ascii=False))
    print(f"кандидатов на позицию (новый поток): среднее {cand['mean_all']:.1f}, p90 {cand['p90_all']:.0f}, "
          f"максимум {cand['max']}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
