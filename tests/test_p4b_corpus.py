""" data/phase4b/corpus.py: ranks, the train / val / slice choice, entities; scan on a tiny parquet """
import numpy as np
import pytest

from data.phase4b.corpus import choose, entities, ranks, scan, slice_rows


def test_ranks_choose_slice():
    n = 1000
    chars = np.full(n, 100, dtype=np.int64)
    r = ranks(n, seed=1)
    assert sorted(r.tolist()) == list(range(n)) and (ranks(n, seed=1) == r).all()
    tr, va = choose(chars, r, 30_000, 5_000)
    assert tr.sum() == 300 and va.sum() == 50 and not (tr & va).any()
    assert r[tr].max() < r[va].min()                    # val: the ranks right after the sample
    sl = slice_rows(chars, r, tr, limit=2_000)
    assert len(sl) == 20 and tr[sl].all() and (np.diff(r[sl]) > 0).all()
    ent = entities({'Q1': ('A', 'a'), 'Q2': ('B', 'b')}, ['A', 'B'], np.array([True, False]))
    assert ent == {'Q1': 0}


def test_scan(tmp_path):
    pa = pytest.importorskip('pyarrow')
    import pyarrow.parquet as pq
    for k in range(2):
        pq.write_table(pa.table({'id': ['1', '2'], 'url': ['u', 'u'], 'title': [f'T{k}a', f'T{k}b'], 'text': ['abc', 'de']}),
                       str(tmp_path / f'f{k}.parquet'))
    meta, titles = scan([str(tmp_path / 'f0.parquet'), str(tmp_path / 'f1.parquet')])
    assert titles == ['T0a', 'T0b', 'T1a', 'T1b'] and meta['chars'].tolist() == [3, 2, 3, 2] and meta['fidx'].tolist() == [0, 0, 1, 1]
