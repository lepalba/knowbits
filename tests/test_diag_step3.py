"""
eval/diag_step3.py (owner's decision of 03.10): the hidden-state points and the memory's share.
"""

import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from eval.diag_step3 import states, vec_metrics     # noqa: E402
from model import GPT, GPTConfig                    # noqa: E402


def model(memory, **kw):
    torch.manual_seed(0)
    return GPT(GPTConfig(n_layer=2, n_head=2, n_embd=32, block_size=32, vocab_size=64,
                         bias=False, dropout=0.0, loop_style='looplm', loop_loss='mean',
                         loop_iters=3, memory=memory, mem_kind='latent', lmem_slots=64,
                         lmem_dk=8, lmem_dv=16, **kw)).eval()


SEQS = [([1, 2, 3, 4, 5], 3), ([6, 7, 8], 2), ([9, 10, 11, 12], 1)]


def test_points_of_a_plain_loop_and_the_last_one_is_the_model_state():
    m = model(False)
    s, calls = states(m, SEQS, 'cpu', batch_size=2)
    assert sorted(s) == ['blk1_p1', 'end_p1', 'end_p2', 'end_p3'] and calls == []
    assert s['end_p3'].shape == (3, 32)
    x = torch.tensor([SEQS[0][0]])
    with torch.no_grad():
        h = m.transformer.h[1](m.transformer.h[0](m.transformer.wte(x) + m.transformer.wpe(
            torch.arange(5))))
    torch.testing.assert_close(s['end_p1'][0], h[0, 3])


def test_memory_reads_on_every_pass_and_a_zero_w_o_adds_nothing():
    m = model(True, mem_layers=(2,), mem_reread=True)
    s, calls = states(m, SEQS, 'cpu', batch_size=2)
    assert [c['it'] for c in calls] == [0, 1, 2]
    assert all(c['idx'].shape == (3, 4) and torch.all(c['ratio'] == 0) for c in calls)
    assert {'mem_p1', 'mem_p2', 'mem_p3'} <= set(s)
    torch.testing.assert_close(s['mem_p2'], s['end_p2'])


def test_vec_metrics_identity():
    a = torch.randn(50, 16)
    m = vec_metrics(a, 3 * a)
    assert m['acc1'] == 1.0 and abs(m['cos_same'] - 1) < 1e-5
