"""
analysis/ckpt_state.py: a run is done by the iteration in its checkpoint. Phase 3.5 runs derive
max_iters from the exposures (max_iters = 0 in the config); the target is then the number the run
wrote into its config.json; done if the stream ran out (out_of_data) or iter >= the estimate minus 0.01 % (owner, 11.10 evening).
"""

import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from analysis.ckpt_state import state   # noqa: E402


def setup(tmp_path, cfg_iters, derived, at, optimizer=True, **extra):
    run = tmp_path / 'run'
    run.mkdir(parents=True)
    cfg = tmp_path / 'cfg.py'
    cfg.write_text(f'max_iters = {cfg_iters}\n')
    if derived is not None:
        (run / 'config.json').write_text(json.dumps({'max_iters': derived}))
    ck = {'iter_num': at} | ({'optimizer': {}} if optimizer else {}) | extra
    torch.save(ck, run / 'ckpt.pt')
    return str(run), str(cfg)


def test_a_pinned_budget_reads_the_config(tmp_path):
    assert state(*setup(tmp_path, 100, None, 100)) == 'done'


def test_a_derived_budget_reads_the_run(tmp_path):
    assert state(*setup(tmp_path, 0, 15000, 15000)) == 'done'


def test_a_derived_budget_is_not_done_halfway(tmp_path):
    assert state(*setup(tmp_path, 0, 15000, 6000)) == 'partial 6000'


def test_without_the_run_config_a_derived_budget_cannot_be_judged(tmp_path):
    assert state(*setup(tmp_path, 0, None, 6000)) == 'broken'


def test_a_derived_budget_is_done_when_the_stream_ran_out_short_of_the_estimate(tmp_path):
    # RU-25, 11.10: all E exposures consumed at 131 060 of the epoch-0 estimate 131 062
    assert state(*setup(tmp_path, 0, 131062, 131060, out_of_data=True)) == 'done'


def test_the_estimate_minus_a_hundredth_of_a_percent_is_done(tmp_path):
    # RU-0, 11.10: stopped at max_iters (131 070 > 131 069) with ~2 iterations of the stream left
    assert state(*setup(tmp_path, 0, 131069, 131070, out_of_data=False)) == 'done'
    assert state(*setup(tmp_path / 'b', 0, 131069, 131069 - 13, out_of_data=False)) == 'done'


def test_short_of_the_tolerance_is_partial(tmp_path):
    assert state(*setup(tmp_path, 0, 131069, 131069 - 14, out_of_data=False)) == 'partial 131055'


def test_a_pinned_budget_ignores_the_flag(tmp_path):
    assert state(*setup(tmp_path, 100, None, 60, out_of_data=True)) == 'partial 60'
