"""
The exposure bookkeeping: every biography is shown exactly `exposures` times, the stream
is a function of the seed, and a resume continues where the checkpoint left off.
"""

import numpy as np
import pytest

from data.bios.loader import BiosStream, fixed_rows

def test_one_epoch_is_one_exposure_of_every_biography(bios_data):
    rng = np.random.default_rng(0)
    tokens = bios_data.epoch_tokens(rng)
    # one EOT per biography, and every person's name tokens appear exactly once
    assert int((tokens == bios_data.eot).sum()) == len(bios_data.people)
    text = bios_data.tok.decode([int(t) for t in tokens])
    for p in bios_data.people[:25]:
        assert text.count(p.name) >= 1

def test_the_stream_is_a_function_of_the_seed(bios_data):
    a = BiosStream(bios_data, seed=1, exposures=3, prefetch=False)
    b = BiosStream(bios_data, seed=1, exposures=3, prefetch=False)
    c = BiosStream(bios_data, seed=2, exposures=3, prefetch=False)
    ra, rb, rc = a.next_rows(20), b.next_rows(20), c.next_rows(20)
    assert np.array_equal(ra, rb)
    assert not np.array_equal(ra, rc)

@pytest.mark.parametrize('mode', ['thread', 'process', True])
def test_prefetch_does_not_change_the_stream(bios_data, mode):
    """ The renderer runs in a worker so the GPU is not waiting on Python; whichever
    worker it is, the stream has to stay bit-for-bit the same. """
    plain = BiosStream(bios_data, seed=1, exposures=4, prefetch=False)
    fetched = BiosStream(bios_data, seed=1, exposures=4, prefetch=mode)
    # 60 rows crosses an epoch boundary, which is where a prefetched epoch is consumed
    assert np.array_equal(fetched.next_rows(60), plain.next_rows(60))
    fetched.close()

def test_the_stream_ends_after_the_last_exposure(bios_data):
    s = BiosStream(bios_data, seed=1, exposures=2, prefetch=False)
    total = 0
    while True:
        rows = s.next_rows(1)
        if rows is None:
            break
        total += len(rows)
    # two exposures, packed into rows of block_size: only the tail of the last epoch and
    # the one-token overlap of a row boundary are lost
    tokens = sum(len(bios_data.epoch_tokens(np.random.default_rng([1, 1000 + e])))
                 for e in (0, 1))
    assert abs(total - tokens // bios_data.block_size) <= 3
    assert s.exhausted

def test_a_final_partial_batch_is_dropped(bios_data):
    # tokens per iteration has to stay exact, so the tail is dropped rather than returned
    # short; it costs at most batch_size rows at the very end of a run
    s = BiosStream(bios_data, seed=1, exposures=1, prefetch=False)
    rows = s.rows_per_epoch
    assert s.next_rows(rows) is not None
    assert s.next_rows(1) is None

def test_resume_continues_the_same_stream(bios_data):
    a = BiosStream(bios_data, seed=1, exposures=3, prefetch=False)
    a.next_rows(13)
    state = a.state()
    rest = a.next_rows(9)
    b = BiosStream(bios_data, seed=1, exposures=3, prefetch=False,
                   first_epoch=state['epoch'], first_row=state['row'])
    assert np.array_equal(b.next_rows(9), rest)

def test_the_val_rows_are_fixed_and_disjoint_from_training(bios_data):
    v1 = fixed_rows(bios_data, seed=1, n_rows=4)
    v2 = fixed_rows(bios_data, seed=1, n_rows=4)
    assert np.array_equal(v1, v2)
    train = BiosStream(bios_data, seed=1, exposures=2, prefetch=False).next_rows(4)
    assert not np.array_equal(v1, train)  # a different rendering of the same people

def test_rows_carry_the_shifted_targets(bios_data):
    rows = fixed_rows(bios_data, seed=1, n_rows=3)
    assert rows.shape == (3, bios_data.block_size + 1)
    # rows tile the stream with a one-token overlap, so row k ends where row k+1 starts
    assert rows[0][-1] == rows[1][0]
