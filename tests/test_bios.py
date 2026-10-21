"""
The generator: unique names, uniform attributes, the knowledge content the whole project
is measured against, and determinism by seed.
"""

import math
from collections import Counter

import numpy as np
import pytest

from data.bios.generate import (ATTRS, DIVERSITY, FRAMES, GENDER_BITS, N0, N_OPENING,
                                N_TEMPLATES, PARSED, bits_per_person, build_world,
                                load_people, sample_people, sample_plan)

def test_knowledge_content_is_47_6_bits():
    # the number the whole stand exists to measure against (the DESIGN notes (not in this repository) section 1)
    assert bits_per_person() + GENDER_BITS == pytest.approx(47.6, abs=0.01)
    assert bits_per_person() == pytest.approx(46.59, abs=0.01)
    assert DIVERSITY['birth_date'] == 12 * 28 * 200
    assert DIVERSITY['work_city'] == 1  # determined by the employer, carries no knowledge

def test_names_are_unique_triples(bios_data):
    people = bios_data.people
    triples = {(p.first, p.middle, p.last) for p in people}
    assert len(triples) == len(people)

def test_no_attribute_value_shares_a_word_with_a_name():
    world = build_world(seed=3)
    names = set(world.first) | set(world.middle) | set(world.last)
    values = (world.cities + world.universities + world.majors + world.employers)
    value_words = {w for v in values for w in v.split()}
    assert names.isdisjoint(value_words)

def test_attributes_are_uniform_and_the_work_city_follows_the_employer():
    world = build_world(seed=2)
    people = sample_people(world, 4000, seed=2)
    for attr, pool in (('birth_city', world.cities), ('university', world.universities),
                       ('major', world.majors), ('employer', world.employers)):
        counts = Counter(p.values[attr] for p in people)
        assert set(counts) <= set(pool)
        expected = len(people) / len(pool)
        # uniform within a generous band: this catches a broken index, not a bad RNG
        assert max(counts.values()) < 4 * expected + 10
        assert len(counts) > 0.8 * min(len(pool), len(people))
    employer_city = {}
    for p in people:
        employer_city.setdefault(p.values['employer'], p.values['work_city'])
        assert employer_city[p.values['employer']] == p.values['work_city']
    genders = Counter(p.gender for p in people)
    assert abs(genders[0] - genders[1]) < 0.1 * len(people)

def test_the_dataset_is_a_function_of_the_seed(tmp_path):
    a, _ = write_two(tmp_path / 'a', seed=5)
    b, _ = write_two(tmp_path / 'b', seed=5)
    c, _ = write_two(tmp_path / 'c', seed=6)
    assert a == b
    assert a != c

def write_two(path, seed):
    from data.bios.generate import write_dataset
    world, people = write_dataset(str(path), 50, seed)
    return [(p.first, p.middle, p.last, p.gender, p.values) for p in people], world

def test_templates_are_50_per_attribute_with_the_value_last():
    for a in ATTRS:
        assert len(FRAMES[a]) == 10
        assert all(f.endswith('{v}') for f in FRAMES[a])
        # templates 0..4 open with the person, which is what lets a biography start with
        # the full name (and what makes the estimator's canonical prompt in distribution)
        for i in range(N_OPENING):
            lead, ph, _ = PARSED[a][i]
            assert lead == '' and ph == '{S}'
    assert N_TEMPLATES == 50

def test_a_biography_is_six_sentences_one_per_attribute(bios_data):
    rng = np.random.default_rng(0)
    for _ in range(50):
        plan = sample_plan(rng)
        assert len(plan) == 6
        assert {a for a, _ in plan} == set(ATTRS)
        assert plan[0][1] < N_OPENING  # the opening sentence carries the full name

def test_biography_text_starts_with_the_full_name(bios_data):
    rng = np.random.default_rng(1)
    for _ in range(50):
        i = int(rng.integers(len(bios_data.people)))
        plan = sample_plan(rng)
        text = bios_data.bio_text(i, plan)
        assert text.startswith(' ' + bios_data.people[i].name)
        assert text.count('.') == 6

def test_every_value_appears_in_its_biography(bios_data):
    rng = np.random.default_rng(2)
    for _ in range(20):
        i = int(rng.integers(len(bios_data.people)))
        text = bios_data.bio_text(i, sample_plan(rng))
        for a in ATTRS:
            assert bios_data.people[i].values[a] in text

def test_token_length_of_a_biography_is_in_the_expected_range(bios_data):
    rng = np.random.default_rng(3)
    lens = [len(bios_data.bio_ids(int(rng.integers(len(bios_data.people))), sample_plan(rng)))
            for _ in range(200)]
    # the PLAN notes (not in this repository) budgets assume ~80 tokens per biography; a big drift invalidates them
    assert 55 < float(np.mean(lens)) < 100
    assert max(lens) < 160

def test_cached_parts_tokenize_like_the_joined_text(bios_data):
    """ The loader concatenates cached token arrays instead of tokenizing text; that is
    only legal if the parts sit on pre-token boundaries. """
    rng = np.random.default_rng(4)
    for _ in range(100):
        i = int(rng.integers(len(bios_data.people)))
        plan = sample_plan(rng)
        assert list(bios_data.bio_ids(i, plan)) == bios_data.tok.encode(bios_data.bio_text(i, plan))

def test_meta_records_the_bit_budget(bios_dir):
    people, meta = load_people(bios_dir)
    assert meta['N'] == len(people)
    assert meta['N0'] == N0
    assert meta['bits_per_person_with_gender'] == pytest.approx(47.6, abs=0.01)
    assert meta['bits_per_name'] == pytest.approx(math.log2(N0 / len(people)), abs=1e-9)
