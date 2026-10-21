"""
Engram-lite (the DESIGN notes (not in this repository) section 3): the hash, the budget, the identity at step 0, and
the property the whole phase rests on -- that on bioS a suffix 3-gram addresses a person.
"""

import math

import pytest
import torch

from flops import flops_per_token, param_counts
from memory import HashedMemory, memory_grad_norm, memory_layers, table_sizes
from model import GPT, GPTConfig

TINY = dict(n_layer=2, n_head=2, n_embd=64, block_size=32, vocab_size=512,
            bias=False, dropout=0.0, mem_layers=(1,))

def build(memory=True, seed=1337, **kw):
    mem_params = kw.pop('mem_params', 40_000)
    args = dict(TINY)
    args.update(kw)
    torch.manual_seed(seed)
    if not memory:
        args.pop('mem_layers', None)
    return GPT(GPTConfig(memory=memory, mem_params=mem_params,
                         mem_dim=32, mem_heads=2, **args))

def tokens(batch=2, length=32, vocab=512, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(vocab, (batch, length), generator=g)

# ---------------------------------------------------------------- sizing

def test_the_table_budget_is_respected():
    sizes, actual = table_sizes(400_000, n_tables=8, mem_dim=64)
    assert len(sizes) == 8
    assert all(s > 1 for s in sizes)
    assert abs(actual - 400_000) / 400_000 < 0.02
    # prime row counts: the modulo has to mix the high bits, not alias on a power of two
    for s in sizes:
        assert all(s % f for f in range(2, int(math.isqrt(s)) + 1))

def test_parameter_counts_separate_tables_from_projections():
    m = build(mem_params=40_000)
    c = param_counts(m)
    assert c['memory'] == m.memory.mem_param_count
    assert c['memory_dense'] == sum(p.numel() for p in m.memory.parameters()) - c['memory']
    assert c['nonembedding'] == c['backbone'] + c['memory'] + c['memory_dense']
    assert c['total'] == c['nonembedding'] + c['embedding']

def test_memory_costs_flops_but_the_lookup_is_free():
    dense = build(memory=False)
    mem = build(mem_params=40_000)
    assert flops_per_token(mem) > flops_per_token(dense)
    # a ten times bigger table is the same number of FLOPs: only the projections cost
    big = build(mem_params=400_000)
    assert flops_per_token(big) == flops_per_token(mem)

def test_attachment_points():
    assert memory_layers(GPTConfig(n_layer=4, memory=True)) == (2,)
    assert memory_layers(GPTConfig(n_layer=8, memory=True)) == (2, 4)
    assert memory_layers(GPTConfig(n_layer=8, memory=True, mem_layers=(1, 3))) == (1, 3)

def test_a_memory_with_no_block_after_it_is_refused():
    """ The row is retrieved at the name and needed at the values, which are further along
    the text; only blocks after the memory can carry it there. The spec default of [2] does
    exactly this at L=2 -- the depth the whole table curve runs at -- so the constructor
    refuses instead of silently measuring "cannot deliver" as "cannot store". """
    with pytest.raises(ValueError, match='at least one block'):
        memory_layers(GPTConfig(n_layer=2, memory=True))
    with pytest.raises(ValueError, match='at least one block'):
        memory_layers(GPTConfig(n_layer=4, memory=True, mem_layers=(4,)))
    assert memory_layers(GPTConfig(n_layer=2, memory=True, mem_layers=(1,))) == (1,)

def test_the_memory_reaches_positions_after_the_address():
    """ What the invariant buys: perturbing the row addressed at position t changes the
    logits at positions after t, which is the only way a retrieved fact can reach the token
    where the value is generated. """
    m = build(mem_params=40_000, n_layer=3, mem_layers=(1,))
    with torch.no_grad():
        m.memory.conv.weight.normal_(0, 0.2)
    m.eval()
    x = tokens(batch=1, length=16)
    with torch.no_grad():
        before, _ = m(x, x)
        row = int(m.memory.hash_indices(x)[0, 4, 0])    # a row addressed at position 4
        m.memory.table[row] += 3.0
        after, _ = m(x, x)
    changed = (before - after).abs().sum(-1) > 0
    assert bool(changed[0, 4]), 'the address position itself must change'
    assert bool(changed[0, 5:].any()), 'later positions must change too, or nothing is delivered'

# ---------------------------------------------------------------- the hash

def test_the_hash_is_deterministic_and_seed_dependent():
    a = build(mem_params=40_000)
    b = build(mem_params=40_000)
    c = build(mem_params=40_000, mem_seed=999)
    x = tokens()
    assert torch.equal(a.memory.hash_indices(x), b.memory.hash_indices(x))
    assert not torch.equal(a.memory.hash_indices(x), c.memory.hash_indices(x))

def test_indices_stay_inside_their_own_table():
    m = build(mem_params=40_000).memory
    idx = m.hash_indices(tokens(batch=4, length=32))
    for j in range(idx.shape[-1]):
        lo = int(m.offsets[j])
        hi = lo + int(m.sizes[j])
        col = idx[..., j]
        assert int(col.min()) >= lo and int(col.max()) < hi

def test_the_hash_spreads_random_tokens_over_the_table():
    m = build(mem_params=200_000).memory
    idx = m.hash_indices(tokens(batch=64, length=32, seed=3))
    for j in range(idx.shape[-1]):
        rows = (idx[..., j] - m.offsets[j]).flatten()
        size = int(m.sizes[j])
        counts = torch.bincount(rows, minlength=size).float()
        # 2048 draws into ~780 rows: nothing pathological, no row taking a large share
        assert counts.max() <= 8, f"table {j}: one row took {int(counts.max())} of {len(rows)}"
        assert counts.gt(0).sum() > 0.5 * min(size, len(rows))

def test_a_suffix_3gram_is_a_persons_address(bios_data):
    """ The claim phase 1 rests on: on the last token of a name the 3-gram is the person,
    the same rows in every rendering of that biography, and different rows for someone else.
    """
    from data.bios.generate import sample_plan
    import numpy as np

    m = build(mem_params=200_000, vocab_size=bios_data.vocab_size).memory
    rng = np.random.default_rng(0)
    rows_of = {}
    for person in range(6):
        name_len = len(bios_data.name_ids[person])
        for _ in range(3):                      # three different renderings
            ids = bios_data.bio_ids(person, sample_plan(rng))
            x = torch.tensor(ids[None, :], dtype=torch.long)
            idx = m.hash_indices(x)
            # the biography opens with the full name, so its last token sits at name_len-1
            rows = tuple(idx[0, name_len - 1].tolist())
            rows_of.setdefault(person, set()).add(rows)
    for person, seen in rows_of.items():
        assert len(seen) == 1, f"person {person} got {len(seen)} different addresses"
    addresses = [next(iter(s)) for s in rows_of.values()]
    assert len(set(addresses)) == len(addresses), "two people share an address"

# ---------------------------------------------------------------- identity at step 0

def test_at_initialisation_the_memory_changes_nothing():
    """ The conv starts at zero, so a run with memory begins from exactly the dense model.
    Any drift here would mean the branches do not start from the same point. """
    dense = build(memory=False)
    mem = build(memory=True, mem_params=40_000)
    dense_sd, mem_sd = dense.state_dict(), mem.state_dict()
    for k in dense_sd:
        assert torch.equal(dense_sd[k], mem_sd[k]), f"{k} differs"
    dense.eval(); mem.eval()
    x = tokens()
    with torch.no_grad():
        a, _ = dense(x, x)
        b, _ = mem(x, x)
    assert torch.equal(a, b)

def test_once_the_conv_is_nonzero_the_memory_does_change_the_output():
    mem = build(mem_params=40_000)
    with torch.no_grad():
        mem.memory.conv.weight.normal_(0, 0.1)
    dense = build(memory=False)
    mem.eval(); dense.eval()
    x = tokens()
    with torch.no_grad():
        assert not torch.equal(dense(x, x)[0], mem(x, x)[0])

# ---------------------------------------------------------------- training

def test_the_tables_get_gradient_and_their_own_optimizer_group():
    m = build(mem_params=40_000)
    with torch.no_grad():
        m.memory.conv.weight.normal_(0, 0.1)   # zero conv would block the gradient at step 0
    opt = m.configure_optimizers(0.1, 1e-3, (0.9, 0.95), 'cpu')
    lrs = [g['lr'] for g in opt.param_groups if 'lr' in g]
    assert pytest.approx(1e-3 * m.config.mem_lr_mult) == max(lrs)
    table_group = [g for g in opt.param_groups if g.get('lr') == max(lrs)][0]
    assert table_group['weight_decay'] == 0.0

    x = tokens()
    _, loss = m(x, x)
    loss.backward()
    grad = m.memory.table.grad
    assert grad is not None and float(grad.abs().sum()) > 0
    assert memory_grad_norm(m) > 0
    # sparse by construction: only the addressed rows move
    touched = (grad.abs().sum(-1) > 0).sum()
    assert 0 < int(touched) < grad.shape[0]

def test_memory_survives_a_checkpoint_round_trip(tmp_path):
    m = build(mem_params=40_000)
    with torch.no_grad():
        m.memory.table.normal_(0, 0.1)
        m.memory.conv.weight.normal_(0, 0.1)
    args = dict(TINY, memory=True, mem_params=40_000, mem_dim=32, mem_heads=2)
    path = tmp_path / 'ckpt.pt'
    torch.save({'model': m.state_dict(), 'model_args': args}, path)
    loaded = torch.load(path, weights_only=False)
    back = GPT(GPTConfig(**loaded['model_args']))
    back.load_state_dict(loaded['model'])
    m.eval(); back.eval()
    x = tokens()
    with torch.no_grad():
        assert torch.equal(m(x)[0], back(x)[0])
    # the hash travels with the checkpoint, otherwise the rows would be re-addressed
    assert torch.equal(m.memory.mult, back.memory.mult)
    assert torch.equal(m.memory.bias, back.memory.bias)


def test_the_table_lr_multiplier_survives_the_schedule():
    """ Множитель lr для таблиц обязан пережить цикл обучения — и до 19.09 не переживал.

    `configure_optimizers` выдавал группе таблиц lr x mem_lr_mult = 5 (Engram: градиенты
    таблиц разрежены), а цикл train.py на каждой итерации присваивал lr всем группам подряд
    и затирал его. Так было во всех прогонах с памятью, включая всю Фазу 1, которая целиком
    про таблицы, и сетку Фазы 3. Тест тогда был зелёный, потому что проверял **конструктор**,
    а свойство исчезало на первой итерации: тест на конструкторе не заменяет теста на цикле,
    и это здесь и пинится.

    Починено 19.09, после закрытия Фазы 3: множитель живёт в `lr_mult`, который расписание не
    трогает, а умножает. **Числа прогонов до 19.09 и после в одну таблицу не складываются.**
    """
    m = build(mem_params=40_000)
    opt = m.configure_optimizers(0.1, 1e-3, (0.9, 0.95), 'cpu')
    assert [g['lr_mult'] for g in opt.param_groups] == [1.0, 1.0, m.config.mem_lr_mult]

    lr = 5e-4                                   # то, что делает цикл train.py каждую итерацию
    for g in opt.param_groups:
        g['lr'] = lr * g.get('lr_mult', 1.0)
    table_group = opt.param_groups[-1]
    assert table_group['lr'] == pytest.approx(lr * m.config.mem_lr_mult)
    assert {g['lr'] for g in opt.param_groups[:2]} == {lr}
    assert min(g['weight_decay'] for g in opt.param_groups) == 0.0


def test_a_model_without_memory_has_no_multiplied_group():
    """ Плотная ветка не должна получить ни группы таблиц, ни множителя: она обязана
    оставаться побитово тем же прогоном, что до появления памяти. """
    m = build(memory=False)
    opt = m.configure_optimizers(0.1, 1e-3, (0.9, 0.95), 'cpu')
    assert all(g.get('lr_mult', 1.0) == 1.0 for g in opt.param_groups)
