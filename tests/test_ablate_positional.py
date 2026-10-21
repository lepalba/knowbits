"""
eval/ablate_positional.py: the oracle name-span mask, and the positional mean ablation that
replaces the table's contribution by its batch mean only on (or only off) the name spans.
"""

import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from eval.ablate_positional import NameSpans, positional_mean   # noqa: E402
from model import GPT, GPTConfig                                # noqa: E402


def test_name_spans_cover_whole_names_of_any_length():
    names = [[5, 6, 7], [8, 9, 10, 11, 12], [20, 21, 22, 23]]
    sp = NameSpans(names, vocab=64, device='cpu')
    seq = [0, 1, 5, 6, 7, 2, 8, 9, 10, 11, 12, 3, 20, 21, 22, 23]
    m = sp(torch.tensor([seq]))[0].tolist()
    want = [t in (5, 6, 7, 8, 9, 10, 11, 12, 20, 21, 22, 23) for t in seq]
    assert m == want
    assert not sp(torch.tensor([[5, 6, 1, 7, 9, 10]])).any()      # a broken triple is no name


def test_positional_mean_touches_only_the_chosen_positions():
    torch.manual_seed(0)
    cfg = GPTConfig(n_layer=2, n_head=2, n_embd=32, block_size=16, vocab_size=64, bias=False,
                    dropout=0.0, memory=True, mem_params=4096, mem_heads=2, mem_dim=64,
                    mem_layers=(1,), mem_conv=False)
    model = GPT(cfg).eval()
    with torch.no_grad():
        for p in model.memory.parameters():
            p.normal_(0, 0.5)
    sp = NameSpans([[5, 6, 7]], vocab=64, device='cpu')
    idx = torch.tensor([[0, 1, 5, 6, 7, 2, 3], [0, 4, 5, 6, 7, 9, 3]])
    h = torch.randn(2, 7, 32)
    with torch.no_grad():
        m = model.memory(h, idx) - h
        on = sp(idx)
        orig = positional_mean(model, sp, 'name')
        got_name = model.memory(h, idx) - h
        model.memory.forward = orig
        positional_mean(model, sp, 'rest')
        got_rest = model.memory(h, idx) - h
    mean = m.mean(0, keepdim=True).expand_as(m)
    torch.testing.assert_close(got_name[on], mean[on])
    torch.testing.assert_close(got_name[~on], m[~on])
    torch.testing.assert_close(got_rest[~on], mean[~on])
    torch.testing.assert_close(got_rest[on], m[on])
