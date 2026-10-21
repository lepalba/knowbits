"""
The bit estimator, on models whose answer is known in closed form (the DESIGN notes (not in this repository)
section 2): an oracle stores exactly log2(D_j) per attribute, a uniform model stores
nothing, and a model that puts probability p on every true token loses exactly
log2(1/p) per token of the value.
"""

import math

import pytest
import torch

from data.bios.generate import ATTRS, DIVERSITY, N0
from eval.knowbits import BitsEvaluator, add_ratios

class Stub(torch.nn.Module):
    """ Teacher-forced logits: probability ~p on the token that actually follows, the rest
    spread uniformly.  p=None gives the uniform model. """

    def __init__(self, vocab_size, p=None):
        super().__init__()
        self.vocab_size = vocab_size
        self.p = p

    def forward(self, idx, targets=None):
        logits = torch.zeros(idx.shape[0], idx.shape[1], self.vocab_size)
        if self.p is not None:
            rest = math.log((1 - self.p) / (self.vocab_size - 1)) if self.p < 1 else -60.0
            logits[:, :-1, :] = rest
            true_logit = math.log(self.p) if self.p < 1 else 0.0
            logits[:, :-1, :].scatter_(2, idx[:, 1:].unsqueeze(-1), true_logit)
        return logits, None

@pytest.fixture(scope='module')
def ev(bios_data):
    return BitsEvaluator(bios_data, subsample=32)

def test_a_uniform_model_stores_nothing(ev, bios_data):
    rep = ev.evaluate(Stub(bios_data.vocab_size), accuracy=False)
    assert rep['bits_total'] == 0.0
    assert rep['bits_name'] == 0.0

def test_an_oracle_stores_exactly_log2_D(ev, bios_data):
    rep = ev.evaluate(Stub(bios_data.vocab_size, p=1.0), accuracy=False)
    n = rep['n_persons']
    for a in ATTRS:
        assert rep['bits_by_attr'][a] / n == pytest.approx(math.log2(DIVERSITY[a]), abs=1e-9)
    # an oracle handed the name is capped by log2(N0), not by log2(N0/N): the *target* in
    # the report is the lower, honest number
    assert rep['bits_name'] / n == pytest.approx(math.log2(N0), abs=1e-9)
    assert rep['target_bits_per_person'] == pytest.approx(
        sum(math.log2(DIVERSITY[a]) for a in ATTRS) + math.log2(N0 / len(bios_data.people)))

def test_probability_p_costs_log2_one_over_p_per_token(ev, bios_data):
    p = 0.9
    rep = ev.evaluate(Stub(bios_data.vocab_size, p=p), accuracy=False)
    n = rep['n_persons']
    for a in ATTRS:
        tokens = sum(len(ev.value_ids[a][i]) for i in ev.subsample) / n
        expected = math.log2(DIVERSITY[a]) - tokens * math.log2(1 / p)
        # the logits are float32, hence a loose absolute tolerance on a ~16 bit number
        assert rep['bits_by_attr'][a] / n == pytest.approx(max(0.0, expected), abs=1e-3)

def test_bits_are_floored_at_zero_per_attribute(ev, bios_data):
    # a model worse than uniform must not lend negative bits to the total
    rep = ev.evaluate(Stub(bios_data.vocab_size, p=1e-4), accuracy=False)
    assert rep['bits_total'] == 0.0

def test_the_accuracy_path_runs_and_reports_every_attribute(ev, bios_data):
    # the stub is teacher forced and cannot generate, so only the plumbing is checked here;
    # the real greedy accuracy is exercised in tests/test_smoke.py on a trained model
    rep = ev.evaluate(Stub(bios_data.vocab_size, p=1.0), accuracy=True)
    assert set(rep['acc_by_attr']) == set(ATTRS)
    assert all(0.0 <= v <= 1.0 for v in rep['acc_by_attr'].values())
    assert 0.0 <= rep['acc_all'] <= 1.0

def test_ratios_use_the_three_parameter_counts(ev, bios_data):
    rep = add_ratios(ev.evaluate(Stub(bios_data.vocab_size, p=1.0), accuracy=False),
                     {'total': 1000, 'backbone': 400, 'memory': 0})
    assert rep['R_total'] == pytest.approx(rep['bits_dataset'] / 1000)
    assert rep['R_backbone'] == pytest.approx(rep['bits_dataset'] / 400)
    assert 'R_memory' not in rep  # no tables in phase 0

def test_the_canonical_prompt_is_the_opening_of_a_biography(ev, bios_data):
    i = 3
    prompt = ev.prompt(i, 'birth_date')
    text = bios_data.tok.decode(prompt)
    assert text.startswith('<|endoftext|> ' + bios_data.people[i].name)
    assert not text.endswith(bios_data.people[i].values['birth_date'])


def test_bits_are_counted_on_the_people_without_questions(bios_data):
    """ Правка 18.09: ворота знания считаются на bio-only людях. Канонический промпт иначе
    спрашивает о том, что лежит в формате вопроса (у сида 3 -- 64.7 % против 96.7 %). """
    pop = [3, 5, 7, 11, 13]
    e = BitsEvaluator(bios_data, subsample=3, population=pop)
    assert e.population == pop
    assert set(e.subsample) <= set(pop) and len(e.subsample) == 3
    all_e = BitsEvaluator(bios_data, subsample=3)
    assert all_e.population == list(range(len(bios_data.people)))
