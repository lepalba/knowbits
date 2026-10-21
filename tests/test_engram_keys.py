"""data/phase4/engram.py (arm G, owner 13.10): the R0 keys in the Engram form -- the BPE n-grams ending at t, no EOT inside, active at t only."""

import torch

from data.phase4.engram import NMAX, EngramKeys


def test_rows_ngrams_ending_at_t():
    k = EngramKeys(1000, seed=3)
    x = torch.tensor([[0, 5, 6, 7, 0, 5, 6, 7]])
    r = k.rows_of(x)                                         # (1, 8, 3)
    assert (r[0, 0] == -1).all() and (r[0, 4] == -1).all()   # EOT positions read nothing
    assert r[0, 1, 0] >= 0 and r[0, 1, 1] == -1 and r[0, 1, 2] == -1        # right after EOT: only the unigram
    assert (r[0, 3] >= 0).all()                              # 5 6 7: n = 1, 2, 3
    assert torch.equal(r[0, 1:4], r[0, 5:8])                 # the same n-grams after the next EOT -> the same rows
    assert ((r >= -1) & (r < 1000)).all()


def test_events_window_is_the_position():
    k = EngramKeys(97)
    x = torch.randint(1, 50, (2, 16))
    ev_row, ev_pos, ev_end = k.events(x)
    assert ev_row.shape == (2, 16 * NMAX)
    ok = ev_row >= 0
    assert torch.equal(ev_end[ok], ev_pos[ok] + 1)
    assert torch.equal(ev_pos[ok], (torch.arange(16 * NMAX) // NMAX).expand(2, -1)[ok])


def test_hash_depends_on_seed_and_n():
    x = torch.tensor([[1, 2, 3, 4]])
    a, b = EngramKeys(10 ** 9, seed=1).rows_of(x), EngramKeys(10 ** 9, seed=2).rows_of(x)
    assert not torch.equal(a, b)
    assert len({int(v) for v in a[0, 3]}) == 3               # n = 1, 2, 3 at the same position -- different rows


def test_candidates_at_most_three():
    from memory import IndexMemory
    from model import GPTConfig
    cfg = GPTConfig(n_embd=16, vocab_size=64, memory=True, mem_kind='index', mem_index_read='sum', mem_dim=16, mem_index_rows=101,
                    mem_key_rule='r0', mem_bus=True, mem_pad_id=0, mem_seed=1)
    m = IndexMemory(cfg)
    x = torch.randint(1, 60, (2, 32))
    x[0, 10] = 0
    ev_row, ev_pos, ev_end = EngramKeys(101).events(x)
    _, mask = m.candidates_from_events(x, ev_row, ev_pos, ev_end)
    n = mask.sum(-1)
    assert n.max() <= NMAX and n[0, 10] == 0 and n[0, 11] == 1 and n[1, 5] == 3


def test_engram_name_slots_every_ngram_inside():
    from data.phase4.evaluate import engram_slots

    class Tok:
        eot_id = 0
    k = EngramKeys(10 ** 6, seed=1)
    ids = [11, 12, 13, 14]
    sl = engram_slots(k, Tok(), ids)
    assert set(sl) == {(s, n) for s in range(4) for n in (1, 2, 3) if s + n <= 4}          # 4 + 3 + 2 = 9 n-grams
    r = k.rows_of(torch.tensor([[0, 11, 12, 13, 14]]))[0]
    assert sl[(1, 3)] == int(r[4, 2]) and sl[(0, 1)] == int(r[1, 0])


def test_combined_keys_and_split_of_the_sum():
    """ arm M+G (owner 15.10): R1 events then G events shifted past R1's rows; e = e_R1 + e_G in the trace """
    from data.phase4.engram import CombinedKeys
    from memory import IndexMemory
    from model import GPTConfig

    class R1:                                                 # a stand-in for loader.Keys: one event per position, window to the end
        n_rows, nmax = 50, 1

        def events(self, x):
            B, T = x.shape
            rows = (x % 50).to(torch.long)
            return rows, torch.arange(T).expand(B, -1).clone(), torch.full((B, T), T)
    c = CombinedKeys(R1(), EngramKeys(40, seed=2, offset=50))
    x = torch.randint(1, 60, (2, 12))
    ev_row, ev_pos, ev_end = c.events(x)
    assert ev_row.shape == (2, 12 * (1 + NMAX)) and c.n_rows == 90 and c.split(12) == 12
    assert (ev_row[:, :12] < 50).all() and ((ev_row[:, 12:] >= 50) | (ev_row[:, 12:] == -1)).all()
    cfg = GPTConfig(n_embd=16, vocab_size=64, memory=True, mem_kind='index', mem_index_read='sum', mem_dim=16, mem_index_rows=90,
                    mem_key_rule='r0', mem_bus=True, mem_pad_id=0, mem_seed=1)
    m = IndexMemory(cfg)
    m.split_nmax = 1
    from data.phase4.loader import localize
    u, loc = localize(ev_row)
    m.ext = (loc, ev_pos, torch.randn(len(u), 16), ev_end)
    m.trace = []
    m(torch.randn(2, 12, 16), x)
    tr = m.trace[0]
    assert torch.allclose(tr['q_r1'] + tr['q_g'], tr['q'], atol=1e-5)
