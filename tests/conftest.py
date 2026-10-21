import os
import sys

import pytest

# make the repo root importable (model.py, flops.py, data/, eval/ live there)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.bios.generate import write_dataset          # noqa: E402
from data.bios.tokenizer import BPETokenizer, path_in  # noqa: E402
from data.bios.generate import sample_corpus          # noqa: E402

TEST_N = 200
TEST_VOCAB = 2048

@pytest.fixture(scope='session')
def bios_dir(tmp_path_factory):
    """ A small bioS dataset with its tokenizer; built once per test session. """
    out = str(tmp_path_factory.mktemp('bios'))
    world, people = write_dataset(out, TEST_N, seed=1)
    tok = BPETokenizer.train(sample_corpus(people, 1, exposures=4), TEST_VOCAB)
    tok.save(path_in(out))
    return out

@pytest.fixture(scope='session')
def bios_data(bios_dir):
    from data.bios.loader import BiosData
    return BiosData(bios_dir, block_size=128)
