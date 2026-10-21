"""
Phase 4b (the PHASE4B notes (not in this repository) section 1.1, choices 1-2 accepted 15.10): the corpus -- a random sample of whole articles of HF
wikimedia/wikipedia 20231101.en.

    rank      every article gets a rank: a random permutation of all articles (seed 1) over (file, row) in file order
    train     the articles of the lowest ranks whose characters sum to `train_chars` -- chosen so that the sample is ≈ 1B tokens of our
              BPE (chars per token measured on the tokenizer slice, then the exact token count is logged)
    val       the next ranks up to `val_chars` (≈ 10M tokens) -- articles outside the sample
    slice     the tokenizer's training text: the first 200M characters of the train articles in rank order
Entities: the people of the export whose sitelink title is the title of a train article.
"""

from __future__ import annotations

import numpy as np


def scan(paths):
    """ pass 1, metadata only: -> dict of arrays (fidx, row, chars) and the list of titles, in file / row order """
    import pyarrow.parquet as pq
    fi, rw, ch, titles = [], [], [], []
    for k, p in enumerate(paths):
        t = pq.read_table(p, columns=['title', 'text'])
        tl = t.column('title').to_pylist()
        n = [len(x) for x in t.column('text').to_pylist()]
        fi.extend([k] * len(tl))
        rw.extend(range(len(tl)))
        ch.extend(n)
        titles.extend(tl)
    return {'fidx': np.array(fi, dtype=np.int32), 'row': np.array(rw, dtype=np.int64), 'chars': np.array(ch, dtype=np.int64)}, titles


def ranks(n, seed=1):
    """ rank of every article (0 = first in the sample order) """
    order = np.random.default_rng([seed, 4002]).permutation(n)
    r = np.empty(n, dtype=np.int64)
    r[order] = np.arange(n)
    return r


def choose(chars, rank, train_chars, val_chars):
    """ -> boolean masks (train, val): the lowest ranks up to train_chars, then the next up to val_chars """
    order = np.argsort(rank, kind='stable')
    cum = np.cumsum(chars[order])
    k_tr = int(np.searchsorted(cum, train_chars, side='left')) + 1
    k_va = int(np.searchsorted(cum, cum[k_tr - 1] + val_chars, side='left')) + 1
    tr = np.zeros(len(chars), dtype=bool)
    va = np.zeros(len(chars), dtype=bool)
    tr[order[:k_tr]] = True
    va[order[k_tr:k_va]] = True
    return tr, va


def slice_rows(chars, rank, train, limit=200_000_000):
    """ the articles of the tokenizer slice: train articles in rank order until `limit` characters """
    idx = np.flatnonzero(train)
    idx = idx[np.argsort(rank[idx], kind='stable')]
    cum = np.cumsum(chars[idx])
    return idx[:int(np.searchsorted(cum, limit, side='left')) + 1]


def entities(people, titles, train):
    """ people {qid: (title, label)} -> {qid: article index} for the people whose title is a train article """
    at = {t: i for i, t in enumerate(titles) if train[i]}
    return {q: at[t] for q, (t, _) in people.items() if t in at}
