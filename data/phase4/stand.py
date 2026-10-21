"""
Phase 4a, the PHASE4 notes (not in this repository) section 1.1 (with the owner's clarifications, the project log, 11.10 10:05): the bioS inserts by classes of exposures.

People: ONE world (build_world(1)) and ONE call sample_people(world, N, seed) for all classes -- names are unique by construction;
the classes are assigned deterministically: a permutation of the people (seed `class_seed`) cut into consecutive blocks of the class
sizes; inside a class the first half of the block is QA (questions in training), the second half bio-only (evaluation of κ).

Documents of a class E: every person has E biographies (the generator's sample_plan / bio_parts, one rng per (seed, person,
exposure)); the class's training questions -- compose.sample_pairs over the class's QA people only (pairs inside the class), their
number q_ratio × the class's biographies (0.826 = 66 102 questions per 80 000 biographies of the 80K stand), drawn in ROUNDS --
unique pairs inside a round, repeats across rounds (owner, 11.10 10:20: the classes E = 100, 300 have too few unique same-city
pairs for the 50/50 Yes/No half without repeats); held-out evaluation
pairs -- over the class's bio-only people. The `older` type needs the first-token tag of the names, i.e. the tokenizer: the
questions are drawn by `questions(...)` once the tokenizer exists (data/phase4/mix.py).

    CLASSES_4A = 10: 40 000, 30: 20 000, 100: 10 000, 300: 4 000      (section 1.1; 74 000 people, 3.2M biographies)
    CLASSES_0  = 10: 100 000, 30: 20 000, 100: 5 000, 300: 2 000       (step 0, owner's amendment 11.10 10:05)
    CLASSES_LOWE = CLASSES_0 + 1, 2, 3, 5: 10 000 each                  (owner 17.10 (в): the floor of exposures)

    python data/phase4/stand.py people $D/phase4/stand_4a --classes 4a
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from data.bios import compose                                           # noqa: E402
from data.bios.generate import (bio_parts, build_world, load_people, meta_dict,  # noqa: E402
                                sample_people, sample_plan)

CLASSES = {'4a': ((10, 40000), (30, 20000), (100, 10000), (300, 4000)),
           '0': ((10, 100000), (30, 20000), (100, 5000), (300, 2000)),
           # owner 17.10 (в): the floor of exposures -- the stand of step 0 plus low classes, 10K people each
           'lowE': ((10, 100000), (30, 20000), (100, 5000), (300, 2000), (1, 10000), (2, 10000), (3, 10000), (5, 10000))}
Q_RATIO = 66102 / 80000                       # questions per biography of the 80K stand (step 6 stands)


def assign(n_people, classes, seed):
    """ -> E per person (int16), qa mask (bool): blocks of a permutation; the first half of a class block is QA """
    perm = np.random.default_rng([seed, 41]).permutation(n_people)
    E = np.zeros(n_people, dtype=np.int16)
    qa = np.zeros(n_people, dtype=bool)
    at = 0
    for e, n in classes:
        block = perm[at:at + n]
        E[block] = e
        qa[block[:n // 2]] = True
        at += n
    assert at == n_people
    return E, qa


def write_people(out_dir, classes, world_seed=1, people_seed=1, class_seed=1):
    os.makedirs(out_dir, exist_ok=True)
    n = sum(c for _, c in classes)
    world = build_world(world_seed)
    people = sample_people(world, n, people_seed)
    E, qa = assign(n, classes, class_seed)
    with open(os.path.join(out_dir, 'persons.jsonl'), 'w') as f:
        for p in people:
            f.write(json.dumps({'pid': p.pid, 'first': p.first, 'middle': p.middle, 'last': p.last, 'gender': p.gender,
                                'values': p.values}) + '\n')
    with open(os.path.join(out_dir, 'meta.json'), 'w') as f:
        json.dump(meta_dict(world, people), f, indent=1)
    np.save(os.path.join(out_dir, 'exposures.npy'), E)
    np.save(os.path.join(out_dir, 'qa_people.npy'), np.flatnonzero(qa))
    np.save(os.path.join(out_dir, 'bio_only.npy'), np.flatnonzero(~qa))
    cfg = {'classes': [list(c) for c in classes], 'world_seed': world_seed, 'people_seed': people_seed, 'class_seed': class_seed,
           'q_ratio': Q_RATIO, 'n_people': n, 'n_bios': int(sum(e * c for e, c in classes)),
           'n_questions': {str(e): int(round(Q_RATIO * e * c)) for e, c in classes}}
    json.dump(cfg, open(os.path.join(out_dir, 'phase4.json'), 'w'), indent=1)
    return people, E, qa, cfg


class Stand:
    def __init__(self, data_dir):
        self.dir = data_dir
        self.people, self.meta = load_people(data_dir)
        self.cfg = json.load(open(os.path.join(data_dir, 'phase4.json')))
        self.E = np.load(os.path.join(data_dir, 'exposures.npy'))
        self.qa = np.load(os.path.join(data_dir, 'qa_people.npy'))
        self.bio = np.load(os.path.join(data_dir, 'bio_only.npy'))
        self.seed = int(self.cfg['class_seed'])

    def classes(self):
        return [int(e) for e, _ in self.cfg['classes']]

    def members(self, e, part=None):
        """ people of class e; part 'qa' / 'bio' / None """
        idx = np.flatnonzero(self.E == e)
        if part == 'qa':
            return np.intersect1d(idx, self.qa)
        if part == 'bio':
            return np.intersect1d(idx, self.bio)
        return idx

    def bio_text(self, k, exposure):
        """ biography number `exposure` (0 .. E-1) of person k: the generator's plan and parts """
        rng = np.random.default_rng([self.seed, 200, int(k), int(exposure)])
        return ''.join(bio_parts(self.people[k], sample_plan(rng)))

    def bios(self):
        """ (person, exposure, text) for every biography of the stand, class by class """
        for e in self.classes():
            for k in self.members(e):
                for x in range(e):
                    yield int(k), x, self.bio_text(k, x)

    def same_city_pairs(self, idx):
        """ unique same-city pairs among idx, the smaller of work_city and birth_city """
        out = []
        for attr in ('work_city', 'birth_city'):
            cnt = {}
            for k in idx:
                c = self.people[int(k)].values[attr]
                cnt[c] = cnt.get(c, 0) + 1
            out.append(sum(m * (m - 1) // 2 for m in cnt.values()))
        return min(out)

    def questions(self, e, tag=None, n=None):
        """ the class's training questions over its QA people, in ROUNDS (owner, 11.10 10:20): compose.sample_pairs draws unique
        pairs inside a round (its own seed), pairs repeat across rounds -- as the 80K stands redrew pairs every epoch. A round holds
        at most 1.5 x the unique same-city pairs (the half of same_city / same_birth that keeps Yes/No at 50/50), so that the
        rejection sampling inside a round stays short. -> (rows, rounds) """
        allowed = self.members(e, 'qa')
        n = int(self.cfg['n_questions'][str(e)]) if n is None else n
        q = len(allowed)
        cap = max(50, min(int(1.5 * self.same_city_pairs(allowed)), q * (q - 1) // 4))
        rows, r = [], 0
        while len(rows) < n:
            m = min(cap, n - len(rows))
            triples, _ = compose.sample_pairs(self.people, m, seed=self.seed * 100000 + e * 100 + r, tag=tag, allowed=allowed)
            rows += compose.render(self.people, triples, seed=self.seed, tag=tag)
            r += 1
        return rows, r

    def eval_pairs(self, e, n=5000, tag=None):
        """ held-out pairs over the class's bio-only people (κ) """
        triples, _ = compose.sample_pairs(self.people, n, seed=self.seed * 1000 + e + 500, tag=tag,
                                          allowed=self.members(e, 'bio'))
        return compose.render(self.people, triples, seed=self.seed, tag=tag)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('people',))
    ap.add_argument('out')
    ap.add_argument('--classes', choices=sorted(CLASSES), required=True)
    a = ap.parse_args(argv)
    _, _, _, cfg = write_people(a.out, CLASSES[a.classes])
    print(json.dumps(cfg))
    return 0


if __name__ == '__main__':
    sys.exit(main())
