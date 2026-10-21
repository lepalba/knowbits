"""
data/phase4/index.py on a tiny mixed stream: every key's df is counted per source; the full name of every person is admitted
(df_bioS >= 2); a bioS template key in every biography is cut by df_max; mixed keys are not counted; the admission table is
monotone in k_text; the stand's name keys are classified as names.
"""

import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

pytest.importorskip('tokenizers')
pa = pytest.importorskip('pyarrow')
import pyarrow.parquet as pq                                            # noqa: E402

from data.phase4 import index, mix                                       # noqa: E402
from data.phase4.stand import Stand, write_people                        # noqa: E402
from data.phase4.tokenizer import train                                  # noqa: E402


def test_index(tmp_path):
    texts = [f'Document {i} says that the Amazon River and photosynthesis matter; the river is long.' for i in range(400)]
    pq.write_table(pa.table({'text': texts}), str(tmp_path / 't.parquet'))
    write_people(str(tmp_path / 'stand'), ((10, 60), (30, 40)))
    s = Stand(str(tmp_path / 'stand'))
    train(texts + [t for _, _, t in list(s.bios())[:300]], str(tmp_path / 'tok.json'), vocab=700)
    mix.main(['--stand', str(tmp_path / 'stand'), '--tokenizer', str(tmp_path / 'tok.json'), '--text', str(tmp_path / 't.parquet'),
              '--text-tokens', '3000', '--val-tokens', '200', '--n-eval', '20', '--out', str(tmp_path / 'mix')])
    index.main([str(tmp_path / 'mix'), '--stand', str(tmp_path / 'stand'), '--tokenizer', str(tmp_path / 'tok.json'),
                '--workers', '2', '--chunk-tokens', '20000'])
    info = json.load(open(tmp_path / 'mix' / 'index_r1.json'))
    z = np.load(tmp_path / 'mix' / 'index_r1.npz')
    allz = np.load(tmp_path / 'mix' / 'index_r1_all.npz')
    rows = [r['rows'] for r in info['admission_table']]
    assert rows == sorted(rows, reverse=True)
    # a name key is cut only by df_max (a first name shared by many people of a tiny stand), never by k_min
    names_all = allz['key_class'] == 0
    adm = np.isin(allz['codes'], z['codes'])
    assert names_all.sum() > 0 and (allz['df_bio'][names_all & ~adm] > 0.02 * info['n_docs_bio']).all()
    assert info['mixed_occurrences'] > 0
    ok_name = z['key_class'] == 0
    assert (z['df_bio'][ok_name] >= 2).all()
    # a template key of every biography is far above df_max
    assert (allz['df_bio'] > 0.02 * info['n_docs_bio']).any()
    assert not (z['df_bio'] > 0.02 * info['n_docs_bio']).any() and not (z['df_text'] > 0.02 * info['n_docs_text']).any()
    # owner 17.10 (в): --k-bio 1 admits the bioS keys seen in one document (the stand of low exposures)
    index.main([str(tmp_path / 'mix'), '--stand', str(tmp_path / 'stand'), '--tokenizer', str(tmp_path / 'tok.json'),
                '--workers', '2', '--chunk-tokens', '20000', '--k-bio', '1'])
    info1 = json.load(open(tmp_path / 'mix' / 'index_r1.json'))
    z1 = np.load(tmp_path / 'mix' / 'index_r1.npz')
    assert info1['k_bio'] == 1 and info1['rows'] >= info['rows'] and set(z['codes'].tolist()) <= set(z1['codes'].tolist())
    one = (allz['df_bio'] == 1) & (allz['df_text'] == 0) & (allz['shape'] >= 0)
    assert np.isin(allz['codes'][one], z1['codes']).all() and not np.isin(allz['codes'][one], z['codes']).any()


def test_text_only_mix_with_extra(tmp_path):
    """ owner 19.10, arm A-std-text: a text-only mix; the extra train text comes AFTER the val slice -- val and the first train documents
    equal those of the mix without the extra """
    texts = [f'Document {i} says that the river number {i} is long and wide; it flows to the sea.' for i in range(600)]
    pq.write_table(pa.table({'text': texts}), str(tmp_path / 't.parquet'))
    train(texts, str(tmp_path / 'tok.json'), vocab=500)
    base = ['--tokenizer', str(tmp_path / 'tok.json'), '--text', str(tmp_path / 't.parquet'), '--text-tokens', '3000', '--val-tokens', '600']
    mix.main(base + ['--out', str(tmp_path / 'm0')])
    mix.main(base + ['--extra-text-tokens', '2000', '--out', str(tmp_path / 'm1')])
    v0, v1 = (np.fromfile(tmp_path / m / 'val.bin', dtype=np.uint16) for m in ('m0', 'm1'))
    assert np.array_equal(v0, v1) and len(v0) > 0
    j0, j1 = (json.load(open(tmp_path / m / 'mix.json')) for m in ('m0', 'm1'))
    assert j0['stand'] is None and j0['bios']['docs'] == 0 and j1['text']['tokens'] >= j0['text']['tokens'] + 2000
    d = np.load(tmp_path / 'm1' / 'docs.npz')
    assert (d['source'] == 0).all()
    from data.phase4.mix import tokenize_text
    from data.phase4.tokenizer import P4Tokenizer
    tok = P4Tokenizer(str(tmp_path / 'tok.json'))
    t0, _ = tokenize_text(tok, [str(tmp_path / 't.parquet')], 3000, 600)
    t1, _ = tokenize_text(tok, [str(tmp_path / 't.parquet')], 3000, 600, extra_tokens=2000)
    assert all(np.array_equal(a, b) for a, b in zip(t0, t1[:len(t0)])) and len(t1) > len(t0)


def test_fineweb_manifest(tmp_path):
    """ release: the manifest names the rows of train / val (and the extra after val) in reading order, with hashes """
    from data.phase4 import fineweb_manifest as fm
    texts = [f'Document {i} says that the river number {i} is long and wide; it flows to the sea.' for i in range(600)]
    pq.write_table(pa.table({'id': [f'id{i}' for i in range(600)], 'text': texts}), str(tmp_path / 't.parquet'))
    train(texts, str(tmp_path / 'tok.json'), vocab=500)
    base = ['--tokenizer', str(tmp_path / 'tok.json'), '--text', str(tmp_path / 't.parquet'), '--text-tokens', '3000', '--val-tokens', '600']
    mix.main(base + ['--out', str(tmp_path / 'm0')])
    mix.main(base + ['--extra-text-tokens', '2000', '--out', str(tmp_path / 'm1')])
    n0 = json.load(open(tmp_path / 'm0' / 'mix.json'))['text']['docs']
    assert fm.main(['--parquet', str(tmp_path / 't.parquet'), '--mix', str(tmp_path / 'm0'), str(tmp_path / 'm1'), '--base-train-docs', str(n0),
                    '--out', str(tmp_path / 'man' / 'm.json'), '--ids']) == 0
    r = json.load(open(tmp_path / 'man' / 'm.json'))
    a, b = r['mixes']['m0'], r['mixes']['m1']
    assert a['train']['first']['id'] == 'id0' and a['val']['first']['row'] == n0 and a['val'] == b['val'] and b['extra']['first']['row'] == n0 + a['val']['documents']
    assert set(a['files']) == {'train.bin', 'val.bin', 'docs.npz'} and len(r['parquet']) == 1
    import gzip as gz
    assert gz.open(tmp_path / 'man' / 'm0_train_ids.txt.gz', 'rt').read().split()[:2] == ['id0', 'id1']
