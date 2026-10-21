"""
eval/latent_probe.py (the STEP3 notes (not in this repository) section 3.1): read points from the generator, and the
invariance metric itself -- on an ORACLE query (the R6' name code at the read point, the same
in a biography and in a question by construction) acc@1 must be exactly 1.
"""

import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.bios.generate import ATTRS                     # noqa: E402
from eval import latent_probe as lp                      # noqa: E402
from memory import HashedMemory                          # noqa: E402
from model import GPTConfig                              # noqa: E402

PEOPLE = list(range(40))


def test_read_points_are_followed_by_the_value(bios_data):
    tok = bios_data.tok
    probe = lp.build(bios_data, PEOPLE)
    for x, (ids, read, names) in zip(PEOPLE, probe['bio']):
        assert ids[0] == bios_data.eot and set(read) == set(ATTRS)
        for a, pos in read.items():
            v = bios_data.value_ids[x][a].tolist()
            assert ids[pos + 1:pos + 1 + len(v)] == v
        assert ids[names[0]:names[0] + len(bios_data.name_ids[x])] == bios_data.name_ids[x].tolist()
    for a in lp.QUESTION_TYPE:
        for x, (ids, pos) in zip(PEOPLE, probe['q'][a]):
            assert pos == len(ids) - 1 and tok.decode([ids[pos]]) == ':'
            name = bios_data.name_ids[x].tolist()
            assert ids[pos - len(name):pos] == name                # " X:" -- the answer about X
    for a in lp.RECORD_BB:
        for x, (ids, pos), (ids0, read0, _) in zip(PEOPLE, probe['bio2'][a], probe['bio']):
            v = bios_data.value_ids[x][a].tolist()
            assert ids[pos + 1:pos + 1 + len(v)] == v
            assert ids[:pos + 1] != ids0[:read0[a] + 1]           # another template


class Oracle(torch.nn.Module):
    """ A stand-in for a model whose memory query IS the R6' name code: at every position the
    query is the table rows of the last name seen, the slots are those rows, α = 1. """

    def __init__(self, data):
        super().__init__()
        cfg = GPTConfig(n_embd=32, memory=True, mem_params=8192, mem_heads=4, mem_dim=16,
                        mem_conv=False, mem_ref=True, mem_key='name',
                        vocab_size=data.vocab_size, mem_name_count=len(data.people),
                        mem_pad_id=data.tok.eot_id)
        torch.manual_seed(0)
        self.code = HashedMemory(cfg)
        self.code.set_names(data.name_ids)
        self.memory = self                      # the probe looks for model.memory.trace
        self.trace = None
        self.config = cfg

    def forward(self, idx):
        rows, valid = self.code.name_rows(idx)
        q = torch.nn.functional.embedding(rows, self.code.table).flatten(2)
        q = q * valid[..., None]
        self.trace.append({'it': 0, 'q': q, 'idx': rows, 'alpha': torch.ones(idx.shape)})
        return None


def test_oracle_code_gives_acc1_of_one(bios_data):
    probe = lp.build(bios_data, PEOPLE)
    inv = lp.invariance(Oracle(bios_data), probe, 'cpu', batch_size=16)
    assert inv['pass'] == 0
    for a in ATTRS:
        r = inv['by_attr'][a]
        assert r['acc1'] == 1.0 and r['jaccard'] == 1.0, (a, r)
        assert abs(r['cos_same'] - 1.0) < 1e-5 and r['cos_diff'] < 0.5
    assert inv['primary']['acc1'] == 1.0


def test_metrics_at_chance_on_unrelated_queries():
    torch.manual_seed(0)
    q1, q2 = torch.randn(500, 64), torch.randn(500, 64)
    s1, s2 = torch.randint(0, 2048, (500, 4)), torch.randint(0, 2048, (500, 4))
    m = lp.metrics(q1, q2, s1, s2)
    assert m['acc1'] < 0.02 and m['jaccard'] < 0.01 and abs(m['cos_same'] - m['cos_diff']) < 0.05
    m = lp.metrics(q1, q1 + 0.01 * torch.randn(500, 64), s1, s1)
    assert m['acc1'] == 1.0 and m['jaccard'] == 1.0


def test_slot_usage():
    tr = [{'it': 0, 'idx': torch.tensor([[[0, 1], [0, 1]]])},
          {'it': 1, 'idx': torch.tensor([[[0, 1], [2, 3]]])}]
    u = lp.slot_usage(tr, 4)
    assert u[0]['used'] == 0.5 and u[1]['used'] == 1.0
    assert abs(u[1]['entropy_norm'] - 1.0) < 1e-9
