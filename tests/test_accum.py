"""
Step 5 (the INDEX notes (not in this repository) section 5): the accumulation -- new people by the unchanged generator, the index grown by the
same admission, the base weights in the grown model with everything but the new rows frozen, and the old rows
bitwise unchanged after training steps.
"""

import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.bios.accum_stand import new_people                          # noqa: E402
from data.bios.generate import build_world, sample_people              # noqa: E402
from data.bios.index_grow import grow                                  # noqa: E402
from memory import accumulation_init                                   # noqa: E402
from model import GPT, GPTConfig                                       # noqa: E402
from textindex import ENTITY, LOWER, pack                              # noqa: E402

EOT, V = 0, 16


def test_new_people_skip_the_old_names_and_get_fresh_ids():
    world = build_world(1)
    old = sample_people(world, 30, 2)            # the same draw: every name collides, the draw must grow
    new, skipped, drawn = new_people(old, world, 30, 2)
    names = {(p.first, p.middle, p.last) for p in old}
    assert len(new) == 30 and [p.pid for p in new] == list(range(30))
    assert not any((p.first, p.middle, p.last) in names for p in new)
    assert drawn > 30 and skipped >= 0
    again, _, _ = new_people(old, world, 30, 2)
    assert [p.name for p in again] == [p.name for p in new]      # deterministic


def test_grow_keeps_every_old_row_and_admits_new_keys_by_the_same_rule():
    tc = np.full(V, LOWER, dtype=np.int8)
    tc[8:] = ENTITY
    c = lambda *t: pack(t, V)
    # old corpus: 100 documents; the old index = {9, (9,10), 3}
    old_codes = np.array(sorted([c(9), c(9, 10), c(3), c(4), c(5, 9)]))
    old_df = {c(9): 2, c(9, 10): 2, c(3): 2, c(4): 1, c(5, 9): 3}
    old_df = np.array([old_df[k] for k in old_codes])
    index = np.array(sorted([c(9), c(9, 10), c(3)]))
    # new corpus: 100 documents
    new_codes = np.array(sorted([c(11), c(11, 12), c(4), c(5, 9), c(1)]))
    new_df = {c(11): 3, c(11, 12): 3, c(4): 1, c(5, 9): 1, c(1): 50}
    new_df = np.array([new_df[k] for k in new_codes])
    g = grow(old_codes, old_df, 100, new_codes, new_df, 100, index, tc, V, k_min=2, df_max=0.02)
    # 11 and (11,12): admitted; 4: df 1+1 = 2 -> admitted, and it occurs in old documents; (5,9): mixed form;
    # 1: df 50 > 0.02·200
    assert set(g['added'].tolist()) == {c(11), c(11, 12), c(4)}
    assert set(g['added_in_old_docs'].tolist()) == {c(4)}
    assert np.all(g['codes'][1:] > g['codes'][:-1])
    assert (g['codes'][g['old_pos']] == index).all() and (~g['is_new']).sum() == len(index)
    assert g['n_docs'] == 200
    assert dict(zip(g['codes'].tolist(), g['df'].tolist()))[c(9)] == 2
    # an old key above the grown df_max stays a row and is counted
    g2 = grow(old_codes, old_df, 100, new_codes, new_df, 100, index, tc, V, k_min=3, df_max=0.02)
    assert c(9) in g2['codes'].tolist() and g2['old_not_readmitted'] == 3


def _model(rows, codes, seed):
    kw = dict(n_layer=2, n_head=2, n_embd=24, block_size=32, vocab_size=V, bias=False, dropout=0.0,
              loop_iters=3, loop_style='looplm', loop_loss='mean', memory=True, mem_kind='index',
              mem_index_read='sum', mem_dim=8, mem_index_rows=rows, mem_pad_id=EOT, mem_seed=seed)
    m = GPT(GPTConfig(**kw))
    m.memory.set_index(codes, np.arange(rows) % 3)
    return m


def test_accumulation_init_loads_the_base_and_trains_only_the_new_rows():
    all_codes = np.array([pack((t,), V) for t in range(1, V)])          # 15 unigram keys, row = token - 1
    old_pick = np.array([0, 2, 3, 5, 7, 8, 11, 13])                     # old keys: tokens 1 3 4 6 8 9 12 14
    torch.manual_seed(0)
    base = _model(len(old_pick), all_codes[old_pick], seed=1)
    with torch.no_grad():
        for p in base.parameters():
            p.add_(0.1 * torch.randn_like(p))
    torch.manual_seed(1)
    grown = _model(len(all_codes), all_codes, seed=2)
    fresh = grown.memory.table.detach().clone()
    frozen = accumulation_init(grown, base.state_dict(), old_pick)
    assert frozen.sum() == len(old_pick) and frozen[old_pick].all()
    bs = base.state_dict()
    for k, v in grown.state_dict().items():
        if k == 'memory.table':
            assert torch.equal(v[old_pick], bs[k]) and torch.equal(v[~frozen], fresh[~frozen])
        elif k not in ('memory.codes', 'memory.row_class', 'memory.n_cand_mean'):
            assert torch.equal(v, bs[k]), k
    assert [n for n, p in grown.named_parameters() if p.requires_grad] == ['memory.table']
    # the grown model reads the old rows where the base does: on tokens with old keys only, the same output
    x = torch.tensor([[EOT, 1, 2, 3, 5, 6, 9, 10, EOT, 12, 14, 15]])
    old_tok = {int(all_codes[i]) >> 2 for i in old_pick}
    x_old = torch.tensor([[t if t == EOT or t in old_tok else 1 for t in x[0].tolist()]])
    base.eval(), grown.eval()
    with torch.no_grad():
        assert torch.allclose(base(x_old)[0], grown(x_old)[0], atol=1e-6)
    # training steps with the loop's gradient mask: the old rows and the backbone stay bitwise
    grown.train()
    before = {k: v.clone() for k, v in grown.state_dict().items()}
    opt = grown.configure_optimizers(0.1, 1e-2, (0.9, 0.95), 'cpu')
    y = torch.roll(x, -1, 1)
    for _ in range(3):
        _, loss = grown(x, y)
        loss.backward()
        grown.memory.table.grad[frozen] = 0
        torch.nn.utils.clip_grad_norm_(grown.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
    after = grown.state_dict()
    for k, v in after.items():
        if k == 'memory.table':
            assert torch.equal(v[frozen], before[k][frozen])
            assert not torch.equal(v[~frozen], before[k][~frozen])
        else:
            assert torch.equal(v, before[k]), k


def test_accum_check_compares_by_codes_and_names_what_moved():
    from eval.accum_check import compare_weights
    all_codes = np.array([pack((t,), V) for t in range(1, V)])
    old_pick = np.array([1, 4, 6, 9])
    torch.manual_seed(0)
    base = _model(len(old_pick), all_codes[old_pick], seed=1)
    grown = _model(len(all_codes), all_codes, seed=2)
    accumulation_init(grown, base.state_dict(), old_pick)
    rep = compare_weights(base.state_dict(), grown.state_dict())
    assert rep['rest_equal'] and rep['old_rows_equal'] and rep['new_rows'] == len(all_codes) - len(old_pick)
    with torch.no_grad():
        grown.memory.table[old_pick[2], 0] += 1e-3
        grown.memory.w_o.weight[0, 0] += 1e-3
    rep = compare_weights(base.state_dict(), grown.state_dict())
    assert not rep['old_rows_equal'] and rep['rest_differ'] == ['memory.w_o.weight']
    assert rep['old_rows_changed'] == 1


def test_5b_trains_the_old_rows_that_are_read_and_nothing_of_the_reader():
    all_codes = np.array([pack((t,), V) for t in range(1, V)])
    old_pick = np.array([0, 2, 3, 5, 7, 8, 11, 13])                     # old keys: tokens 1 3 4 6 8 9 12 14
    torch.manual_seed(0)
    base = _model(len(old_pick), all_codes[old_pick], seed=1)
    with torch.no_grad():
        for p in base.parameters():
            p.add_(0.1 * torch.randn_like(p))
    grown = _model(len(all_codes), all_codes, seed=2)
    accumulation_init(grown, base.state_dict(), old_pick)                # 5b: the mask is not applied
    before = {k: v.clone() for k, v in grown.state_dict().items()}
    opt = grown.configure_optimizers(0.1, 1e-2, (0.9, 0.95), 'cpu')
    x = torch.tensor([[EOT, 1, 2, 3, 5, 6, 9, 10, EOT, 12, 15]])          # old keys read: 1 3 6 9 12; 4 8 14 absent
    for _ in range(3):
        _, loss = grown(x, torch.roll(x, -1, 1))
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    after = grown.state_dict()
    moved = (after['memory.table'] != before['memory.table']).any(-1)
    assert set(np.flatnonzero(moved.numpy()) + 1) == {1, 2, 3, 5, 6, 9, 10, 12, 15}
    for k, v in after.items():
        if k != 'memory.table':
            assert torch.equal(v, before[k]), k
