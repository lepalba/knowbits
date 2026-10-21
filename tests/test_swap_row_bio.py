"""
eval/swap_row_bio.py (owner, 05.10): the memory of arms C, C′ reads Y's row at every addressed
position of X's biography; with Y = X it is plain greedy decoding.
"""

import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from eval import latent_probe as lp                      # noqa: E402
from eval.swap_row_bio import RowSwap, greedy_rows       # noqa: E402
from model import GPT, GPTConfig                         # noqa: E402


def c_model(data):
    cfg = GPTConfig(n_layer=2, n_head=2, n_embd=32, block_size=128, vocab_size=data.vocab_size,
                    bias=False, dropout=0.0, loop_iters=3, loop_style='looplm', loop_loss='mean',
                    memory=True, mem_kind='person', mem_dim=16, mem_layers=(1,),
                    mem_name_count=len(data.people), mem_pad_id=data.tok.eot_id)
    torch.manual_seed(0)
    m = GPT(cfg).eval()
    m.memory.set_names(data.name_ids)
    with torch.no_grad():
        m.memory.w_o.weight.normal_(0, 0.5)
    return m


def prefix(data, i, attr='birth_city'):
    ids, read, _ = lp.bio(data, i, lp.plan_of(i, 1))
    return ids[:read[attr] + 1]


def test_with_its_own_row_it_is_plain_greedy(bios_data):
    m = c_model(bios_data)
    p = prefix(bios_data, 3)
    x = torch.tensor([p])
    want = []
    with torch.no_grad():
        for _ in range(4):
            logits, _ = m(x)
            nxt = int(logits[0, -1].argmax())
            want.append(nxt)
            x = torch.cat([x, torch.tensor([[nxt]])], 1)
    with RowSwap(m.memory) as sw:
        got = greedy_rows(m, sw, [p], [3], 4, 'cpu')
    assert got == [want]
    assert 'person_rows' not in vars(m.memory)


def test_the_addressed_positions_read_the_row_of_y(bios_data):
    m = c_model(bios_data)
    x = torch.tensor([prefix(bios_data, 3)])
    ids0, valid0 = m.memory.person_rows(x)
    with RowSwap(m.memory) as sw:
        sw.ys = torch.tensor([7])
        ids, valid = m.memory.person_rows(x)
    assert torch.equal(valid, valid0) and valid.any()
    assert (ids[valid] == 7).all() and (ids0[valid] == 3).all()
