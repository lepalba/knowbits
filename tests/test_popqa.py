"""
eval/popqa.py: SQuAD normalization, the inclusion match of PopQA, quartiles of s_pop, greedy generation cut at the new line.
"""

import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from eval import popqa                                                  # noqa: E402


def test_match():
    assert popqa.normalize('The  Politician!') == 'politician'
    assert popqa.hit(' He was a politician from Ohio', ['politician', 'pol'])
    assert popqa.hit('POL.', ['politician', 'pol.'])
    assert not popqa.hit('a farmer', ['politician'])
    assert not popqa.hit('anything', [''])


def test_quartiles():
    rows = [{'s_pop': p} for p in range(100)]
    q, _ = popqa.quartiles(rows)
    assert [int((q == k).sum()) for k in range(4)] == [25, 25, 25, 25]


class Tok:
    eot_id = 0
    vocab = ['\n' if i == 10 else chr(ord('a') + i % 26) for i in range(64)]
    def encode(self, s):
        return [ord(c) % 50 + 1 for c in s]
    def decode(self, ids):
        return ''.join('\n' if i == 10 else chr(ord('a') + i % 26) for i in ids)


class Model(torch.nn.Module):
    """ always emits token 3 then the new line (10) """
    def forward(self, x):
        T = x.shape[1]
        logits = torch.zeros(x.shape[0], T, 64)
        nxt = 10 if T % 2 else 3
        logits[:, -1, nxt] = 1
        return logits, None


def test_generate_cut_at_newline():
    g = popqa.generate(Model(), Tok(), ['Q: ab A:', 'Q: abc A:'], 'cpu', max_new=6)
    assert all('\n' not in s and s and len(s) <= 2 for s in g)          # the first token never blank (owner 16.10), cut at the new line
