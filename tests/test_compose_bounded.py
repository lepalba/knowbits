"""
data/bios/compose_bounded.py: the bounded string cache returns the same ids as the plain
tokenizer, across cache clears.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.bios import compose_bounded              # noqa: E402
from data.bios.tokenizer import BPETokenizer, path_in   # noqa: E402


def test_ids_survive_cache_clears(bios_dir, monkeypatch):
    monkeypatch.setattr(compose_bounded, 'CAP', 3)
    bounded = BPETokenizer.load(path_in(bios_dir))
    plain = BPETokenizer.load(path_in(bios_dir))
    texts = [f' Who was born first, Person {i} or Person {i + 1}? Answer: Person {i}'
             for i in range(20)] * 2
    for t in texts:
        assert bounded.encode_chunk(t) == plain.encode(t)
        assert len(bounded._chunk_cache) <= 3
