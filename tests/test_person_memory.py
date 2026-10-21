"""
Phase 3.5, arms C and C′ (the PHASE35 notes (not in this repository) section 2.1): the oracle memory with one row per
person, indexed by the person's id in the generator, and the injection gap of C′ (read before
the third pass, mem_pass=2 with block number 0).
"""

import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from eval.knowbits import BitsEvaluator          # noqa: E402
from eval.latent_probe import slot_usage         # noqa: E402
from memory import PersonMemory                  # noqa: E402
from model import GPT, GPTConfig                 # noqa: E402

ATTR = 'birth_city'


def person_mem(data, d=32, dv=16):
    cfg = GPTConfig(n_embd=d, memory=True, mem_kind='person', mem_dim=dv,
                    vocab_size=data.vocab_size, mem_name_count=len(data.people),
                    mem_pad_id=data.tok.eot_id)
    m = PersonMemory(cfg)
    m.set_names(data.name_ids)
    with torch.no_grad():
        m.w_o.weight.normal_(0, 0.5)
    return m


def ids_valid(m, ids):
    i, v = m.person_rows(torch.tensor([ids]))
    return i[0], v[0]


def test_the_row_is_the_generator_id_in_a_biography_and_in_a_question(bios_data):
    m = person_mem(bios_data)
    ev = BitsEvaluator(bios_data, subsample=4)
    tok = bios_data.tok
    for p in range(len(bios_data.people)):
        bio = ev.prompt(p, ATTR)                                          # EOT name tail
        q = [tok.eot_id] + tok.encode_chunk(f' {bios_data.people[p].name}:')
        ib, vb = ids_valid(m, bio)
        iq, vq = ids_valid(m, q)
        assert vb[-1] and vq[-1]
        assert int(ib[-1]) == int(iq[-1]) == p


def test_nothing_is_read_before_a_name_or_after_the_document_ends(bios_data):
    m = person_mem(bios_data)
    tok = bios_data.tok
    name = bios_data.name_ids[0].tolist()
    filler = tok.encode_chunk(' was born in')
    ids = [tok.eot_id] + filler + name + filler + [tok.eot_id] + filler
    _, v = ids_valid(m, ids)
    n_end = 1 + len(filler) + 2                     # the third token of the name
    assert not v[:n_end].any()
    assert v[n_end:1 + len(filler) + len(name) + len(filler)].all()
    assert not v[-(len(filler) + 1):].any()         # the new document has no name yet
    x = torch.tensor([ids])
    h = torch.randn(1, len(ids), 32)
    with torch.no_grad():
        out = m(h, x)
    assert torch.equal(out[0, :n_end], h[0, :n_end])  # invalid positions add nothing
    assert not torch.equal(out[0, n_end:], h[0, n_end:])


def test_the_last_name_wins_inside_a_document(bios_data):
    m = person_mem(bios_data)
    a, b = bios_data.name_ids[0].tolist(), bios_data.name_ids[1].tolist()
    i_ab, _ = ids_valid(m, [bios_data.tok.eot_id] + a + b)
    assert int(i_ab[-1]) == 1


def toy_mem(names, vocab=50):
    cfg = GPTConfig(n_embd=8, memory=True, mem_kind='person', mem_dim=4, vocab_size=vocab,
                    mem_name_count=len(names), mem_pad_id=0)
    m = PersonMemory(cfg)
    m.set_names(names)
    return m


def test_a_shared_three_token_prefix_is_resolved_on_the_fourth_token():
    # people 0 and 1 share their first three tokens (as 15 pairs do on N320000_s1)
    m = toy_mem([[5, 6, 7, 8], [5, 6, 7, 9, 10], [11, 12, 13]])
    for p, name in enumerate([[5, 6, 7, 8], [5, 6, 7, 9, 10], [11, 12, 13]]):
        ids, valid = m.person_rows(torch.tensor([[0, 3] + name + [4]]))
        assert valid[0, -1] and int(ids[0, -1]) == p
    ids, valid = m.person_rows(torch.tensor([[0, 3, 5, 6, 7]]))   # the shared prefix alone
    assert not valid.any()


def test_a_name_that_is_a_prefix_of_another_has_no_perfect_hash():
    with pytest.raises(AssertionError):
        toy_mem([[5, 6, 7], [5, 6, 7, 8]])


def test_slot_usage_counts_only_positions_with_an_address(bios_data):
    m = person_mem(bios_data)
    tok = bios_data.tok
    ids = [tok.eot_id] + tok.encode_chunk(' was born in') + bios_data.name_ids[3].tolist()
    m.trace = []
    with torch.no_grad():
        m(torch.randn(1, len(ids), 32), torch.tensor([ids]))
    use = slot_usage(m.trace, m.slots)[0]
    assert use['used'] == pytest.approx(1 / len(bios_data.people))
    assert torch.isnan(m.trace[0]['alpha'][0, :3]).all()


def looped(data, **kw):
    cfg = dict(n_layer=2, n_head=2, n_embd=32, block_size=64, vocab_size=data.vocab_size,
               bias=False, dropout=0.0, loop_iters=3, loop_style='looplm', loop_loss='mean')
    cfg.update(kw)
    torch.manual_seed(0)
    model = GPT(GPTConfig(**cfg))
    if model.memory is not None:
        model.memory.set_names(data.name_ids)
    return model.eval()


def mem_kw(data, **kw):
    return dict(memory=True, mem_kind='person', mem_dim=16, mem_name_count=len(data.people),
                mem_pad_id=data.tok.eot_id, **kw)


def batch(data, n=4, width=48):
    ev = BitsEvaluator(data, subsample=n)
    rows = []
    for p in range(n):
        ids = (ev.prompt(p, ATTR) + data.value_ids[p][ATTR].tolist() + ev.prompt(p + n, ATTR))
        rows.append((ids + [data.tok.eot_id] * width)[:width])
    x = torch.tensor(rows)
    return x[:, :-1].contiguous(), x[:, 1:].contiguous()


def test_arm_c_starts_as_the_model_without_memory(bios_data):
    """ W_o = 0 and a memory that seeds itself: at init C is R3′ bit for bit. """
    x, y = batch(bios_data)
    dense = looped(bios_data)
    c = looped(bios_data, **mem_kw(bios_data, mem_layers=(1,)))
    with torch.no_grad():
        ld, Ld, pd = dense(x, y, return_iter_losses=True)
        lc, Lc, pc = c(x, y, return_iter_losses=True)
    assert torch.equal(ld, lc) and torch.equal(pd, pc)


def test_arm_c_reads_once_between_block_1_and_2_of_the_first_pass(bios_data):
    x, _ = batch(bios_data)
    c = looped(bios_data, **mem_kw(bios_data, mem_layers=(1,)))
    c.memory.trace = []
    with torch.no_grad():
        c(x)
    assert [t['it'] for t in c.memory.trace] == [0]


def test_arm_c_prime_injects_only_before_the_third_pass(bios_data):
    """ C′ (mem_pass=2, block 0, T=4): the memory is read once, on pass 3, before its first
    block. Passes 1-2 are untouched -- their logits and their per-pass losses L_1, L_2 are those
    of the model without memory -- and from pass 3 on the memory acts. """
    x, y = batch(bios_data)
    dense = looped(bios_data, loop_iters=4)
    cp = looped(bios_data, loop_iters=4, **mem_kw(bios_data, mem_layers=(0,), mem_pass=2))
    with torch.no_grad():
        cp.memory.w_o.weight.normal_(0, 0.5)
        cp.memory.trace = []
        _, _, pc = cp(x, y, return_iter_losses=True)
        assert [t['it'] for t in cp.memory.trace] == [2]
        cp.memory.trace = None
        _, _, pd = dense(x, y, return_iter_losses=True)
        assert torch.equal(pc[:2], pd[:2])
        assert not torch.allclose(pc[2:], pd[2:])
        for T in (1, 2):
            assert torch.equal(cp(x, y, loop_iters=T)[0], dense(x, y, loop_iters=T)[0])
        assert not torch.allclose(cp(x, y, loop_iters=3)[0], dense(x, y, loop_iters=3)[0])


def test_the_injection_point_is_checked(bios_data):
    with pytest.raises(ValueError):          # block 0 means "before a pass" only with mem_pass
        looped(bios_data, **mem_kw(bios_data, mem_layers=(0,)))
    with pytest.raises(AssertionError):      # a pass that does not exist
        looped(bios_data, **mem_kw(bios_data, mem_layers=(0,), mem_pass=3))


def test_only_the_rows_of_the_people_in_the_batch_get_a_gradient(bios_data):
    x, y = batch(bios_data, n=4)
    c = looped(bios_data, **mem_kw(bios_data, mem_layers=(1,)))
    with torch.no_grad():
        c.memory.w_o.weight.normal_(0, 0.5)
    c.train()
    _, loss = c(x, y)
    loss.backward()
    hit = (c.memory.table.grad.abs().sum(1) > 0).nonzero().flatten().tolist()
    assert set(hit) <= set(range(8)) and set(range(4)) <= set(hit)


def test_a_person_memory_round_trips_through_a_checkpoint(bios_data):
    a = looped(bios_data, **mem_kw(bios_data, mem_layers=(1,)))
    b = GPT(GPTConfig(**a.config.__dict__))
    b.load_state_dict(a.state_dict())
    assert torch.equal(a.memory.codes, b.memory.codes)
    assert torch.equal(a.memory.ids, b.memory.ids)
    x, _ = batch(bios_data)
    assert torch.equal(a.memory.person_rows(x)[0], b.memory.person_rows(x)[0])
