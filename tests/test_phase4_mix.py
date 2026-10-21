"""
data/phase4/mix.py: the stream holds every biography of every class E times, the class's questions, the text prefix whole
documents in order, EOT before every document; the doc table points at the documents; val is the text right after the prefix.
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

from data.phase4 import mix                                              # noqa: E402
from data.phase4.stand import Stand, write_people                        # noqa: E402
from data.phase4.tokenizer import P4Tokenizer, train                     # noqa: E402

CLASSES = ((10, 60), (30, 40))


def test_stream(tmp_path):
    texts = [f'Document number {i} talks about photosynthesis and the {i}th river.' for i in range(300)]
    pq.write_table(pa.table({'text': texts}), str(tmp_path / 't.parquet'))
    write_people(str(tmp_path / 'stand'), CLASSES)
    s = Stand(str(tmp_path / 'stand'))
    train(texts + [t for _, _, t in list(s.bios())[:200]], str(tmp_path / 'tok.json'), vocab=600)
    mix.main(['--stand', str(tmp_path / 'stand'), '--tokenizer', str(tmp_path / 'tok.json'), '--text', str(tmp_path / 't.parquet'),
              '--text-tokens', '1000', '--val-tokens', '300', '--n-eval', '20', '--out', str(tmp_path / 'mix')])
    tok = P4Tokenizer(str(tmp_path / 'tok.json'))
    info = json.load(open(tmp_path / 'mix' / 'mix.json'))
    d = np.load(tmp_path / 'mix' / 'docs.npz')
    mm = np.memmap(tmp_path / 'mix' / 'train.bin', dtype=np.uint16, mode='r')
    assert len(mm) == info['tokens_total'] == int(d['length'].sum())
    assert (mm[d['offset']] == tok.eot_id).all() and int((mm == tok.eot_id).sum()) == len(d['offset'])
    src = d['source']
    assert int((src == mix.BIO).sum()) == 10 * 60 + 30 * 40
    for e, n in CLASSES:
        assert int(((src == mix.BIO) & (d['cls'] == e)).sum()) == e * n
        assert int(((src == mix.QUESTION) & (d['cls'] == e)).sum()) == int(round(s.cfg['q_ratio'] * e * n))
    k = int(np.flatnonzero(src == mix.BIO)[0])
    text = tok.decode(mm[d['offset'][k] + 1:d['offset'][k] + d['length'][k]])
    assert s.people[int(d['person'][k])].name in text
    n_text = info['text']['docs']
    assert info['text']['tokens'] >= 1000 and n_text < 300
    val = np.memmap(tmp_path / 'mix' / 'val.bin', dtype=np.uint16, mode='r')
    first_val = tok.decode(val[1:int(np.flatnonzero(val == tok.eot_id)[1]) if (val == tok.eot_id).sum() > 1 else len(val)])
    assert first_val == texts[n_text]                       # val starts right after the training prefix
