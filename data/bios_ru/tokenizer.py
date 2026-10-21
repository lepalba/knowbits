"""
Step 6 (the BIOS_RU notes (not in this repository) 1.3): the joint EN + RU BPE of bioS-RU. The stand's tokenizer (data/bios/tokenizer.py) is ASCII-only --
Cyrillic would fall into its punctuation class -- so the wrapper has its own class: the same BPE, with a Cyrillic letter class
in the pre-tokenization and Cyrillic (plus '—', '«', '»', '’') in the base alphabet. On ASCII text the pre-tokenization is the
stand's one, token for token (test). data/bios/ is not changed; the κ estimator (eval/compose.evaluate) takes the tokenizer
as an argument and is used unchanged (data/bios_ru/eval_compose.py).
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from data.bios.tokenizer import BASE_ALPHABET, SPECIALS, BPETokenizer, train_bpe   # noqa: E402

CYR = 'А-Яа-яЁё'
PATTERN_RU = re.compile(rf" ?[A-Za-z]+| ?[{CYR}]+| ?[0-9]+| ?[^\sA-Za-z0-9{CYR}]+|\s+")
BASE_RU = BASE_ALPHABET + tuple(chr(c) for c in range(ord('А'), ord('я') + 1)) + ('Ё', 'ё', '—', '«', '»', '’')


def pre_tokenize(text):
    return PATTERN_RU.findall(text)


class RuBPETokenizer(BPETokenizer):

    def encode(self, text):
        out = []
        for w in pre_tokenize(text):
            out.extend(self._bpe_word(w))
        return out

    def save(self, path):
        with open(path, 'w') as f:
            json.dump({'version': 1, 'pattern': 'ru', 'specials': list(self.specials), 'base': list(self.base),
                       'merges': [list(m) for m in self.merges]}, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        assert d.get('pattern') == 'ru', f'{path}: not a bioS-RU tokenizer'
        return cls(d['merges'], base=tuple(d['base']), specials=tuple(d['specials']))

    @classmethod
    def train(cls, texts, vocab_size, base=BASE_RU, specials=SPECIALS):
        counts = defaultdict(int)
        for t in texts:
            for w in pre_tokenize(t):
                counts[w] += 1
        return cls(train_bpe(dict(counts), vocab_size, base, specials), base=base, specials=specials)
