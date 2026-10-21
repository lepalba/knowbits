"""
data/phase4/stand.py (the PHASE4 notes (not in this repository) 1.1, owner 11.10): one world, one sample_people call, deterministic classes; QA / bio-only
halves inside every class; biographies by the generator; questions only among the class's QA people, in rounds.
"""

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.bios.generate import build_world, sample_people              # noqa: E402
from data.phase4.stand import Stand, write_people                       # noqa: E402

SMALL = ((10, 400), (30, 200), (100, 100), (300, 40))


def make(tmp_path):
    write_people(str(tmp_path), SMALL)
    return Stand(str(tmp_path))


def test_classes_halves_and_one_world(tmp_path):
    s = make(tmp_path)
    assert len(s.people) == 740
    names = [p.name for p in s.people]
    assert len(set(names)) == len(names)                         # one call: unique by construction
    ref = sample_people(build_world(1), 740, 1)                     # the generator, called as a library
    assert [p.name for p in ref] == names
    for e, n in SMALL:
        assert len(s.members(e)) == n
        assert len(s.members(e, 'qa')) == n // 2 and len(s.members(e, 'bio')) == n - n // 2
    assert not set(s.qa.tolist()) & set(s.bio.tolist())


def test_deterministic(tmp_path):
    a = make(tmp_path / 'a')
    b = make(tmp_path / 'b')
    assert np.array_equal(a.E, b.E) and np.array_equal(a.qa, b.qa)
    assert a.bio_text(5, 3) == b.bio_text(5, 3)


def test_biographies_per_class(tmp_path):
    s = make(tmp_path)
    bios = list(s.bios())
    assert len(bios) == sum(e * n for e, n in SMALL)
    per = {}
    for k, x, text in bios:
        per[k] = per.get(k, 0) + 1
        assert text.startswith(' ' + s.people[k].name) or s.people[k].name in text
    assert all(per[k] == s.E[k] for k in per)


def test_questions_inside_the_class_and_rounds(tmp_path):
    write_people(str(tmp_path / 'q'), ((300, 400), (10, 400)))
    s = Stand(str(tmp_path / 'q'))
    rows, rounds = s.questions(300, n=3000)
    qa = set(s.members(300, 'qa').tolist())
    assert len(rows) == 3000 and rounds > 1                      # 200 QA people: few same-city pairs, repeats across rounds
    keys = [(min(r['i'], r['j']), max(r['i'], r['j']), r['type']) for r in rows]
    assert len(set(keys)) < len(keys)
    assert all(r['i'] in qa and r['j'] in qa for r in rows)
    ev = s.eval_pairs(10, n=100)
    bio = set(s.members(10, 'bio').tolist())
    assert all(r['i'] in bio and r['j'] in bio for r in ev)
