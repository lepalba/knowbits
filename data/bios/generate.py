"""
bioS(N): N synthetic people, six attributes each, 50 sentence templates per attribute,
random sentence order.  The point of the stand is that the knowledge content is known
exactly: with the diversities below a person carries log2(S0) = 47.6 bits (46.6 without
the gender bit, which the estimator does not score), so "how many bits does the model
store" is a measurement rather than a guess.

Diversity (the DESIGN notes (not in this repository) section 1):

    gender          2           1.000 bits
    birth date      12*28*200  16.036 bits
    birth city      200         7.644 bits
    university      300         8.229 bits
    major           100         6.644 bits
    employer        263         8.039 bits
    work city       determined by the employer, 0 bits
                               ------
                               47.592 bits

Names are drawn from 400 x 400 x 1000 = 160M first/middle/last triples; the model can at
best store log2(N0/N) bits per name beyond knowing that the person exists.

Rendering is done in *parts*: every part starts at a pre-token boundary of the tokenizer
(a space, or the sentence-final period), so the loader can cache the token ids of the
template pieces and of each person's name and values, and assemble a biography by
concatenating int arrays instead of re-tokenizing text.  tests/test_bios.py checks that
the concatenation equals the tokenization of the joined text.

Usage:
    python data/bios/generate.py --N=20000 --seed=1 --out=data/bios/N20000_s1
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------- the six attributes

ATTRS = ('birth_date', 'birth_city', 'university', 'major', 'employer', 'work_city')

N_FIRST = 400
N_MIDDLE = 400
N_LAST = 1000
N0 = N_FIRST * N_MIDDLE * N_LAST  # 160M name triples

N_CITIES = 200
N_UNIVERSITIES = 300
N_MAJORS = 100
N_EMPLOYERS = 263

MONTHS = ('January', 'February', 'March', 'April', 'May', 'June',
          'July', 'August', 'September', 'October', 'November', 'December')
DAYS = 28        # 1..28, so that every (month, day) pair is legal
YEAR0, N_YEARS = 1900, 200

# diversity of each attribute as a *value count*; work_city is a function of the employer
DIVERSITY = {
    'birth_date': len(MONTHS) * DAYS * N_YEARS,
    'birth_city': N_CITIES,
    'university': N_UNIVERSITIES,
    'major': N_MAJORS,
    'employer': N_EMPLOYERS,
    'work_city': 1,
}
GENDER_BITS = 1.0

def bits_per_person():
    """ Knowledge content of one person's attributes, gender excluded (the estimator does
    not score gender: it is carried by pronouns all over the biography). """
    return sum(math.log2(DIVERSITY[a]) for a in ATTRS)

# ---------------------------------------------------------------- word pools

ONSETS = ('b', 'br', 'c', 'ch', 'cl', 'cr', 'd', 'dr', 'f', 'fl', 'fr', 'g', 'gl', 'gr',
          'h', 'j', 'k', 'kr', 'l', 'm', 'n', 'p', 'pl', 'pr', 'r', 's', 'sh', 'sk',
          'sl', 'sn', 'sp', 'st', 't', 'th', 'tr', 'v', 'w', 'y', 'z', 'qu')
NUCLEI = ('a', 'e', 'i', 'o', 'u', 'ai', 'ea', 'ee', 'ia', 'oa', 'ou', 'ei')
CODAS = ('', 'n', 'r', 'l', 's', 'm', 't', 'd', 'k', 'ng', 'rn', 'll', 'th', 'st')

CITY_SUFFIXES = ('ton', 'ville', 'burg', 'field', 'port', 'ridge', 'haven', 'stead')
UNI_SUFFIXES = ('University', 'Institute', 'College', 'Academy')
MAJOR_SUFFIXES = ('ology', 'onomy', 'istry', 'ics', 'etics', 'ography')
EMPLOYER_SUFFIXES = ('Systems', 'Labs', 'Group', 'Works', 'Dynamics', 'Industries',
                     'Technologies')

def _syllable(rng):
    return (ONSETS[rng.integers(len(ONSETS))] + NUCLEI[rng.integers(len(NUCLEI))]
            + CODAS[rng.integers(len(CODAS))])

def _stems(rng, count, used, n_syllables=2):
    """ `count` distinct pronounceable stems, capitalized, none of them seen before. """
    out = []
    while len(out) < count:
        w = ''.join(_syllable(rng) for _ in range(n_syllables)).capitalize()
        if w in used:
            continue
        used.add(w)
        out.append(w)
    return out

def _suffixed(rng, count, used, suffixes, separator=''):
    """ Stems with a suffix glued on (city, major) or appended as a second word
    (university, employer).  The full string is what has to be unique, but the stems are
    kept out of `used` as well, so that no attribute value shares a word with a name. """
    out = []
    while len(out) < count:
        stem = ''.join(_syllable(rng) for _ in range(2)).capitalize()
        suffix = suffixes[rng.integers(len(suffixes))]
        w = stem + separator + suffix
        if stem in used or w in out:
            continue
        used.add(stem)
        out.append(w)
    return out

@dataclass
class World:
    """ The value lists every person is drawn from, plus the employer -> city map. """
    seed: int
    first: list
    middle: list
    last: list
    cities: list
    universities: list
    majors: list
    employers: list
    employer_city: list  # employer index -> city index

    def value_lists(self):
        return {'birth_city': self.cities, 'university': self.universities,
                'major': self.majors, 'employer': self.employers}

def build_world(seed):
    rng = np.random.default_rng([seed, 0])
    used = set()
    first = _stems(rng, N_FIRST, used)
    middle = _stems(rng, N_MIDDLE, used)
    last = _stems(rng, N_LAST, used)
    cities = _suffixed(rng, N_CITIES, used, CITY_SUFFIXES)
    universities = _suffixed(rng, N_UNIVERSITIES, used, UNI_SUFFIXES, separator=' ')
    majors = _suffixed(rng, N_MAJORS, used, MAJOR_SUFFIXES)
    employers = _suffixed(rng, N_EMPLOYERS, used, EMPLOYER_SUFFIXES, separator=' ')
    employer_city = [int(i) for i in rng.integers(N_CITIES, size=N_EMPLOYERS)]
    return World(seed=seed, first=first, middle=middle, last=last, cities=cities,
                 universities=universities, majors=majors, employers=employers,
                 employer_city=employer_city)

# ---------------------------------------------------------------- people

@dataclass
class Person:
    pid: int
    first: str
    middle: str
    last: str
    gender: int          # 0 = he/his, 1 = she/her
    values: dict = field(default_factory=dict)  # attribute -> value string

    @property
    def name(self):
        return f"{self.first} {self.middle} {self.last}"

def sample_people(world, n, seed):
    """ n people with distinct name triples and independent uniform attributes. """
    rng = np.random.default_rng([seed, 1])
    assert n <= N0 // 100, f"N={n} is too close to the {N0} available name triples"
    seen, people = set(), []
    while len(people) < n:
        need = n - len(people)
        fi = rng.integers(N_FIRST, size=need)
        mi = rng.integers(N_MIDDLE, size=need)
        li = rng.integers(N_LAST, size=need)
        gender = rng.integers(2, size=need)
        month = rng.integers(len(MONTHS), size=need)
        day = rng.integers(DAYS, size=need)
        year = rng.integers(N_YEARS, size=need)
        city = rng.integers(N_CITIES, size=need)
        uni = rng.integers(N_UNIVERSITIES, size=need)
        major = rng.integers(N_MAJORS, size=need)
        emp = rng.integers(N_EMPLOYERS, size=need)
        for k in range(need):
            triple = (int(fi[k]), int(mi[k]), int(li[k]))
            if triple in seen:
                continue  # redrawn on the next pass; collisions are rare at N << N0
            seen.add(triple)
            e = int(emp[k])
            people.append(Person(
                pid=len(people),
                first=world.first[triple[0]],
                middle=world.middle[triple[1]],
                last=world.last[triple[2]],
                gender=int(gender[k]),
                values={
                    'birth_date': f"{MONTHS[month[k]]} {day[k] + 1}, {YEAR0 + year[k]}",
                    'birth_city': world.cities[city[k]],
                    'university': world.universities[uni[k]],
                    'major': world.majors[major[k]],
                    'employer': world.employers[e],
                    'work_city': world.cities[world.employer_city[e]],
                }))
            if len(people) == n:
                break
    return people

# ---------------------------------------------------------------- templates

# Five sentence prefixes x ten frames = 50 templates per attribute.  Template index
# t = prefix_index * 10 + frame_index, so templates 0..4 are the prefix-free frames that
# start with the person (the ones a biography may open with, and the one the bit estimator
# prompts with).
PREFIXES = ('', 'According to the record, ', 'As the registry notes, ',
            'It is documented that ', 'The archive states that ')

# {S} subject: the full name in the opening sentence, a nominative pronoun afterwards
# {P} possessive pronoun (his/her), never a name
# {O} the full name, in an oblique position
FRAMES = {
    'birth_date': (
        "{S} was born on {v}",
        "{S} came into the world on {v}",
        "{S} has a birth date of {v}",
        "{S} was delivered on {v}",
        "{S} celebrates a birthday dated {v}",
        "{P} birth date is {v}",
        "{P} date of birth is {v}",
        "The birth date of {O} is {v}",
        "Records list the date of birth of {O} as {v}",
        "The registry gives the birthday of {O} as {v}",
    ),
    'birth_city': (
        "{S} was born in {v}",
        "{S} spent the first years of life in {v}",
        "{S} comes from the city of {v}",
        "{S} entered the world in the city of {v}",
        "{S} grew up in {v}",
        "{P} birthplace is {v}",
        "{P} home town is {v}",
        "The birth city of {O} is {v}",
        "Records place the birth of {O} in {v}",
        "The registry lists the hometown of {O} as {v}",
    ),
    'university': (
        "{S} studied at {v}",
        "{S} received education at {v}",
        "{S} graduated from {v}",
        "{S} completed a degree at {v}",
        "{S} enrolled at {v}",
        "{P} alma mater is {v}",
        "{P} degree comes from {v}",
        "The university of {O} is {v}",
        "Records show the studies of {O} at {v}",
        "The diploma of {O} was issued by {v}",
    ),
    'major': (
        "{S} focused on the field of {v}",
        "{S} majored in {v}",
        "{S} specialized in the area of {v}",
        "{S} holds a degree in {v}",
        "{S} devoted the student years to {v}",
        "{P} major is {v}",
        "{P} field of study is {v}",
        "The specialization of {O} is {v}",
        "Records list the major of {O} as {v}",
        "The academic field of {O} is {v}",
    ),
    'employer': (
        "{S} works for {v}",
        "{S} is employed by {v}",
        "{S} holds a position at {v}",
        "{S} joined the staff of {v}",
        "{S} earns a salary at {v}",
        "{P} employer is {v}",
        "{P} job is at {v}",
        "The employer of {O} is {v}",
        "Records show the employment of {O} at {v}",
        "The payroll of {O} is handled by {v}",
    ),
    'work_city': (
        "{S} works in the city of {v}",
        "{S} lives and works in {v}",
        "{S} commutes every morning in {v}",
        "{S} keeps an office in {v}",
        "{S} spends the working days in {v}",
        "{P} workplace is located in {v}",
        "{P} office is in {v}",
        "The working city of {O} is {v}",
        "Records place the workplace of {O} in {v}",
        "The office of {O} stands in {v}",
    ),
}

N_FRAMES = 10
N_TEMPLATES = len(PREFIXES) * N_FRAMES
# frames that open with the person and can therefore start a biography
N_OPENING = 5

def _parse(frame):
    """ frame -> (lead, placeholder, mid); the value slot is always last. """
    assert frame.endswith('{v}'), frame
    body = frame[:-len(' {v}')]
    for ph in ('{S}', '{P}', '{O}'):
        if ph in body:
            lead, mid = body.split(ph)
            return lead.strip(), ph, mid.strip()
    raise AssertionError(f"no person placeholder in {frame!r}")

PARSED = {a: tuple(_parse(f) for f in FRAMES[a]) for a in ATTRS}
for _a in ATTRS:
    assert len(FRAMES[_a]) == N_FRAMES
    assert all(PARSED[_a][_i][0] == '' and PARSED[_a][_i][1] == '{S}'
               for _i in range(N_OPENING)), f"{_a}: templates 0..4 must open with {{S}}"

PRONOUNS = {0: {'{S}': 'he', '{P}': 'his', '{O}': 'him'},
            1: {'{S}': 'she', '{P}': 'her', '{O}': 'her'}}

NAME_SLOT = '\x00name'    # sentinel parts, replaced by the caller (or by the token cache)
VALUE_SLOT = '\x00value'

def sentence_skeleton(attr, tidx, opening, gender):
    """ The parts of one sentence, with the person's name and the attribute value left as
    sentinels.  Every part starts at a pre-token boundary: with a space, except the final
    period, which the tokenizer's pattern keeps separate anyway. """
    pidx, fidx = divmod(tidx, N_FRAMES)
    prefix = PREFIXES[pidx]
    lead, ph, mid = PARSED[attr][fidx]
    if prefix and lead:
        lead = lead[0].lower() + lead[1:]  # "It is documented that the birth date of ..."
    head = (prefix + lead).strip()
    if ph == '{O}' or (ph == '{S}' and opening):
        subject = NAME_SLOT
    else:
        subject = PRONOUNS[gender][ph]
        if not head:
            subject = subject.capitalize()
    parts = []
    if head:
        parts.append(' ' + head)
    parts.append(NAME_SLOT if subject is NAME_SLOT else ' ' + subject)
    if mid:
        parts.append(' ' + mid)
    parts.append(VALUE_SLOT)
    parts.append('.')
    return parts

def sentence_parts(person, attr, tidx, opening):
    """ sentence_skeleton with the sentinels filled in. """
    out = []
    for part in sentence_skeleton(attr, tidx, opening, person.gender):
        if part is NAME_SLOT:
            out.append(' ' + person.name)
        elif part is VALUE_SLOT:
            out.append(' ' + person.values[attr])
        else:
            out.append(part)
    return out

def sample_plan(rng):
    """ One exposure of one biography: the order of the six sentences and the template of
    each.  The opening sentence uses the full name and a prefix-free frame, so that every
    biography starts with the name (which is what makes the name-bit estimate clean). """
    order = rng.permutation(len(ATTRS))
    plan = [(ATTRS[order[0]], int(rng.integers(N_OPENING)))]
    for a in order[1:]:
        plan.append((ATTRS[a], int(rng.integers(N_TEMPLATES))))
    return plan

def bio_parts(person, plan):
    parts = []
    for i, (attr, tidx) in enumerate(plan):
        parts.extend(sentence_parts(person, attr, tidx, opening=(i == 0)))
    return parts

def render_bio(person, rng):
    return ''.join(bio_parts(person, sample_plan(rng)))

# ---------------------------------------------------------------- corpus sampling

def sample_corpus(people, seed, exposures=1, limit=None):
    """ A deterministic stream of rendered biographies, used to train the tokenizer and to
    eyeball the stand.  The training loader (data/bios/loader.py) does the same sampling on
    token ids instead of strings. """
    out = []
    for e in range(exposures):
        rng = np.random.default_rng([seed, 100 + e])
        order = rng.permutation(len(people))
        for i in order:
            out.append(render_bio(people[i], rng))
            if limit is not None and len(out) >= limit:
                return out
    return out

# ---------------------------------------------------------------- dataset on disk

def meta_dict(world, people):
    return {
        'version': 1,
        'seed': world.seed,
        'N': len(people),
        'N0': N0,
        'attrs': list(ATTRS),
        'diversity': {a: DIVERSITY[a] for a in ATTRS},
        'bits_per_person': bits_per_person(),          # gender excluded, 46.6
        'bits_per_person_with_gender': bits_per_person() + GENDER_BITS,  # 47.6
        'bits_per_name': math.log2(N0 / len(people)),  # what a name can carry at this N
        'n_templates': N_TEMPLATES,
        'n_prefixes': len(PREFIXES),
        'n_frames': N_FRAMES,
        'pools': {'first': world.first, 'middle': world.middle, 'last': world.last,
                  'cities': world.cities, 'universities': world.universities,
                  'majors': world.majors, 'employers': world.employers},
        'employer_city': world.employer_city,
        'months': list(MONTHS), 'days': DAYS, 'year0': YEAR0, 'n_years': N_YEARS,
    }

def write_dataset(out_dir, n, seed, n_sample=20):
    os.makedirs(out_dir, exist_ok=True)
    world = build_world(seed)
    people = sample_people(world, n, seed)
    with open(os.path.join(out_dir, 'persons.jsonl'), 'w') as f:
        for p in people:
            f.write(json.dumps({'pid': p.pid, 'first': p.first, 'middle': p.middle,
                                'last': p.last, 'gender': p.gender,
                                'values': p.values}) + '\n')
    with open(os.path.join(out_dir, 'meta.json'), 'w') as f:
        json.dump(meta_dict(world, people), f, indent=1)
    with open(os.path.join(out_dir, 'sample.txt'), 'w') as f:
        for text in sample_corpus(people, seed, limit=n_sample):
            f.write(text.strip() + '\n')
    return world, people

def load_people(out_dir):
    people = []
    with open(os.path.join(out_dir, 'persons.jsonl')) as f:
        for line in f:
            d = json.loads(line)
            people.append(Person(pid=d['pid'], first=d['first'], middle=d['middle'],
                                 last=d['last'], gender=d['gender'], values=d['values']))
    with open(os.path.join(out_dir, 'meta.json')) as f:
        meta = json.load(f)
    return people, meta

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='generate a bioS(N) dataset')
    ap.add_argument('--N', type=int, required=True)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', type=str, default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   f"N{args.N}_s{args.seed}")
    world, people = write_dataset(out, args.N, args.seed)
    print(f"wrote {len(people)} people to {out}")
    print(f"knowledge per person: {bits_per_person():.3f} bits (gender excluded), "
          f"{bits_per_person() + GENDER_BITS:.3f} with gender; "
          f"names up to {math.log2(N0 / len(people)):.2f} bits")
    print(f"total in the dataset: "
          f"{len(people) * (bits_per_person() + math.log2(N0 / len(people))) / 1e6:.2f} Mbit")
    print('--- sample ---')
    for text in sample_corpus(people, args.seed, limit=3):
        print(text.strip())
