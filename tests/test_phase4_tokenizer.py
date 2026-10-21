"""
data/phase4/tokenizer.py: the byte-level BPE wrapper -- EOT is id 0, encode/decode round-trips any text (byte level), and the
vocabulary strings give the R1 token kinds: a token with a leading space and a letter opens a word, a piece of a multi-byte letter
is a word piece, never punctuation.
"""

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

pytest.importorskip('tokenizers')

import wordkeys as wk                                                   # noqa: E402
from data.phase4.tokenizer import EOT, train                            # noqa: E402

CORPUS = ["Jaibeir Brosnain Quoustbou was born on September 19, 1951. He studied Physics at Sokkris Institute.",
          "The photosynthesis rate depends on light, CO2 and temperature; café owners in Zürich disagree.",
          "Who is older, Jaibeir Brosnain Quoustbou, or Sainfeas Treengslain Fearnleak? Jaibeir: 1951."] * 50


def test_roundtrip_eot_and_kinds(tmp_path):
    tok = train(CORPUS, str(tmp_path / 'tok.json'), vocab=400)
    assert tok.eot_id == 0 and tok.vocab[0] == EOT
    for t in CORPUS[:3] + ['naïve résumé — 東京 😀']:
        assert tok.decode(tok.encode(t)) == t
    kinds = wk.token_kinds(tok.vocab, specials=(EOT,))
    ids = tok.encode(' Jaibeir was')
    assert kinds[ids[0]] == wk.START
    assert all(kinds[i] in (wk.CONT, wk.START) for i in tok.encode(' Zürich'))
    assert kinds[tok.encode(',')[0]] == wk.PUNCT
