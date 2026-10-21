"""
Phase 3.5 result files (the PHASE35 notes (not in this repository) section 4): the GPU-resident column and the row of a run.
"""

import json
import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from analysis import p35_result                  # noqa: E402
from analysis.gpu_resident import resident       # noqa: E402
from flops import flops_per_token, param_counts  # noqa: E402
from model import GPT, GPTConfig                 # noqa: E402

SMALL = dict(n_layer=2, n_head=2, n_embd=32, block_size=16, vocab_size=64, bias=False,
             dropout=0.0, loop_iters=3, loop_style='looplm', loop_loss='mean')


def test_the_memory_is_counted_apart_and_marked_by_where_it_can_live():
    dense = GPT(GPTConfig(**SMALL))
    r = resident(dense, 2, 16, 'cpu')
    assert r['params_bf16'] == param_counts(dense)['total'] * 2
    assert r['memory_bf16'] == 0 and r['memory_placement'] is None

    person = GPT(GPTConfig(**SMALL, memory=True, mem_kind='person', mem_dim=8,
                           mem_name_count=100, mem_layers=(1,)))
    r = resident(person, 2, 16, 'cpu')
    c = param_counts(person)
    assert r['memory_bf16'] == 100 * 8 * 2 == c['memory'] * 2
    assert r['params_bf16'] == (c['total'] - c['memory']) * 2   # the projections stay on GPU
    assert r['memory_placement'] == 'behind_bus'

    latent = GPT(GPTConfig(**SMALL, memory=True, mem_kind='fixedkey', lmem_slots=64,
                           lmem_dk=8, lmem_dv=8, mem_layers=(2,)))
    assert resident(latent, 2, 16, 'cpu')['memory_placement'] == 'gpu'


def test_without_cuda_nothing_is_guessed():
    r = resident(GPT(GPTConfig(**SMALL)), 2, 16, 'cpu')
    assert r['act_infer'] is None and r['act_train_peak'] is None and r['gpu_resident'] is None


def test_the_flop_reference_is_r3prime_by_the_same_formula():
    model = GPT(GPTConfig(**p35_result.R3P))
    assert p35_result.r3p_flops() == flops_per_token(model)


def test_a_run_row_reads_the_full_budget_record(tmp_path):
    run = tmp_path / 'p35_x'
    run.mkdir()
    model = GPT(GPTConfig(**p35_result.R3P))
    fpt = flops_per_token(model)
    (run / 'config.json').write_text(json.dumps({
        'git_hash': 'abc', 'config': {'bios_n': 40000}, 'max_iters': 100,
        'budget': {'params': param_counts(model), 'flops_per_token': fpt * 4 / 3},
        'bios': {'N': 40000, 'exposures': 1000, 'vocab_size': 8192}}))
    acc = {'birth_date': 0.95, 'birth_city': 0.80, 'university': 0.9, 'major': 0.9,
           'employer': 0.9, 'work_city': 0.9}
    recs = [{'iter': 50, 'acc_by_attr': {k: 0.1 for k in acc}, 'bits_per_person': 1.0,
             'bits_dataset': 4e4, 'R_backbone': 0.01},
            {'iter': 100, 'acc_by_attr': acc, 'bits_per_person': 40.0, 'bits_dataset': 1.6e6,
             'R_backbone': 1.35, 'full': True, 'n_persons': 20000}]
    (run / 'bits.jsonl').write_text('\n'.join(json.dumps(r) for r in recs) + '\n')
    (run / 'compose.json').write_text(json.dumps({'eval_pairs': {'accuracy': 0.6,
                                                                 'choice_accuracy': 0.75},
                                                  'eval_qa': {'accuracy': 0.99}}))
    r = p35_result.build(str(run))
    assert r['recall'] == 0.80 and r['knowledge_gate'] is False and r['recall_full_eval']
    assert r['recall_mean'] == pytest.approx((0.95 + 0.80 + 4 * 0.9) / 6)
    assert r['recall_by_attr'] == acc
    assert r['kappa'] == pytest.approx(0.5) and r['kappa_qa'] == pytest.approx(0.98)
    assert r['bits_per_person'] == 40.0 and r['bits_per_backbone_param'] == 1.35
    assert r['flops_rel_r3p'] == pytest.approx(4 / 3)
    assert r['gpu_resident'] is None and r['N'] == 40000


def fake_run(root, name, N, bits, mem=0):
    run = root / name
    run.mkdir()
    (run / 'config.json').write_text(json.dumps({
        'budget': {'params': {'memory': mem, 'backbone': 1000}, 'flops_per_token': None},
        'bios': {'N': N}}))
    (run / 'bits.jsonl').write_text(json.dumps({
        'iter': 1, 'acc_by_attr': {'a': 0.9}, 'bits_per_person': bits / N,
        'bits_dataset': bits}) + '\n')
    return str(run)


def test_bits_per_memory_param_is_the_difference_of_the_systems(tmp_path):
    a = [fake_run(tmp_path, f'a{i}', 80000, b) for i, b in enumerate((2.0e6, 2.2e6, 2.4e6))]
    c = [fake_run(tmp_path, f'c{i}', 80000, b, mem=1_000_000)
         for i, b in enumerate((3.0e6, 3.2e6, 3.4e6))]
    r = p35_result.bits_per_memory_param(c, a)
    assert r['mean'] == pytest.approx(1.0) and r['ref_bits_mean'] == pytest.approx(2.2e6)
    assert r['per_run'] == pytest.approx([0.8, 1.0, 1.2])
    other = fake_run(tmp_path, 'a_other_N', 40000, 1e6)
    with pytest.raises(AssertionError):
        p35_result.bits_per_memory_param(c, a[:2] + [other])
    with pytest.raises(AssertionError):                         # no memory: nothing to divide by
        p35_result.bits_per_memory_param(a, a)
