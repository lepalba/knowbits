"""
The equivalence every generative metric in this project inherits: batched decoding must
return exactly what decoding one prompt at a time returns.

nanoGPT has no attention mask, so padding inside a batch is read as prompt text and shifts
the position embeddings. On the phase-2 calibration checkpoint that turned 87.5% into 16.2%
and closed the gate of a whole phase on an artefact. `eval/generate.py` therefore batches by
exact length; this file is what keeps it that way, for iGSM now and for the phase-3
chain-of-thought metric later.
"""

import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from eval.generate import greedy              # noqa: E402
from model import GPT, GPTConfig              # noqa: E402

VOCAB = 64


class Tok:
    """ The two attributes greedy() touches, so the test needs no corpus. """
    eot_id = 0


def model_and_prompts(seed=0, lengths=(5, 9, 5, 12, 7, 9)):
    torch.manual_seed(1337)
    model = GPT(GPTConfig(n_layer=2, n_head=2, n_embd=32, block_size=64, vocab_size=VOCAB,
                          bias=False, dropout=0.0)).eval()
    g = torch.Generator().manual_seed(seed)
    prompts = [[1] + torch.randint(2, VOCAB, (n,), generator=g).tolist() for n in lengths]
    return model, prompts


@pytest.mark.parametrize('batch_size', [2, 3, 8, 64])
def test_batched_equals_unbatched(batch_size):
    model, prompts = model_and_prompts()
    one, cut_one = greedy(model, prompts, Tok, 12, 'cpu', batch_size=1)
    many, cut_many = greedy(model, prompts, Tok, 12, 'cpu', batch_size=batch_size)
    assert one == many
    assert cut_one == cut_many


def test_order_is_preserved_even_though_batching_is_by_length():
    """ greedy() groups by length internally; the caller must still get its own order back,
    or every answer would be scored against the wrong problem. """
    model, prompts = model_and_prompts(lengths=(12, 5, 9, 5))
    outs, _ = greedy(model, prompts, Tok, 6, 'cpu', batch_size=4)
    for prompt, out in zip(prompts, outs):
        single, _ = greedy(model, [prompt], Tok, 6, 'cpu', batch_size=1)
        assert out == single[0]


def test_the_budget_never_pushes_the_prompt_out_of_the_context_window():
    """ The model reads x[:, -block_size:]; a budget larger than what is left of the window
    would silently amputate the prompt, and the wrong answers that follow would be counted as
    mistakes rather than as truncations. """
    torch.manual_seed(1337)
    model = GPT(GPTConfig(n_layer=2, n_head=2, n_embd=32, block_size=16, vocab_size=VOCAB,
                          bias=False, dropout=0.0)).eval()
    prompt = [1] + [2] * 12                      # 13 of the 16 positions
    outs, cut = greedy(model, [prompt], Tok, 100, 'cpu')
    assert len(outs[0]) <= 16 - len(prompt)
    assert cut[0] is True                        # and the truncation is reported, not hidden
