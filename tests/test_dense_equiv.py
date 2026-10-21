"""
The dense baseline must stay bit-identical to the nanoGPT commit this repo forked from:
every branch of every phase is compared against it, so a silent drift in model.py would
invalidate the whole project.
"""

import os
import subprocess
import types

import pytest
import torch

from model import GPT, GPTConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NANOGPT_COMMIT = '3adf61e'  # the upstream nanoGPT commit this repo forked from

TINY = dict(n_layer=2, n_head=2, n_embd=32, block_size=16, vocab_size=64,
            bias=False, dropout=0.0)

# model.py at the fork point, verbatim below an MIT notice (release, owner 21.10: the release has no nanoGPT history to `git show` from)
FIXTURE = os.path.join(ROOT, 'tests', 'fixtures', f'nanogpt_model_{NANOGPT_COMMIT}.py')
MARKER = f'# ---- end of the notice; model.py at {NANOGPT_COMMIT} follows verbatim ----\n'


def original_source():
    return open(FIXTURE).read().split(MARKER, 1)[1]


def test_the_fixture_is_the_upstream_file():
    """ where the history exists, the fixture is byte for byte the upstream model.py """
    r = subprocess.run(['git', 'show', f'{NANOGPT_COMMIT}:model.py'], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip(f"no nanoGPT history here ({r.stderr.strip()}): the fixture is the reference")
    assert original_source() == r.stdout


def load_original_nanogpt():
    """ model.py as it was at the fork point, exec'd into a throwaway module. """
    mod = types.ModuleType('nanogpt_original')
    exec(compile(original_source(), 'nanogpt_original/model.py', 'exec'), mod.__dict__)
    return mod

@pytest.mark.parametrize('bias', [False, True])
def test_dense_is_bit_identical_to_original_nanogpt(bias):
    orig = load_original_nanogpt()
    args = dict(TINY, bias=bias)

    torch.manual_seed(1337)
    ref = orig.GPT(orig.GPTConfig(**args))
    torch.manual_seed(1337)
    ours = GPT(GPTConfig(**args))

    ref_sd, our_sd = ref.state_dict(), ours.state_dict()
    assert list(ref_sd.keys()) == list(our_sd.keys())
    for k in ref_sd:
        assert torch.equal(ref_sd[k], our_sd[k]), f"{k} differs"

    ref.eval(); ours.eval()
    g = torch.Generator().manual_seed(0)
    x = torch.randint(args['vocab_size'], (2, args['block_size']), generator=g)
    y = torch.randint(args['vocab_size'], (2, args['block_size']), generator=g)
    with torch.no_grad():
        ref_logits, ref_loss = ref(x, y)
        our_logits, our_loss = ours(x, y)
    assert torch.equal(ref_logits, our_logits)
    assert torch.equal(ref_loss, our_loss)
