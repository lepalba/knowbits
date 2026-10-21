"""
Step 6 (the BIOS_RU notes (not in this repository) 1.1): writes the dictionaries of bioS-RU ONCE, from the world of a bioS seed and the rule files
(data/bios_ru/data/translit.json, suffixes.json); afterwards they are data, read by data/bios_ru/lang.py.

    first_names.json   EN first name -> {"ru": Russian form, "gender": "m" | "f"}  (the dictionary of 1.1; the grammatical gender
                       of the Russian form: "f" if it ends in -а, else "m" -- the generator's first names are not gendered)
    names_ru.json      EN middle / last name -> Russian form (the transliteration rule, written out for the record)
    values_ru.json     attribute group -> {EN value -> RU value}: cities, universities, majors, employers

Checks (assertions): the transliteration is injective over every stem of the world; every Russian value is unique within its
group; no declined form of a name word (two oblique cases, 1.1) equals the nominative of another stem.

    python data/bios_ru/build_dicts.py --seed 1
"""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from data.bios.generate import (CITY_SUFFIXES, EMPLOYER_SUFFIXES, MAJOR_SUFFIXES, UNI_SUFFIXES,  # noqa: E402
                                build_world)

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
CONSONANTS = set('бвгджзклмнпрстфхцчшщ')


def load_rules():
    tr = json.load(open(os.path.join(DATA, 'translit.json')))['table']
    sf = json.load(open(os.path.join(DATA, 'suffixes.json')))
    return tr, sf


def translit(word, table):
    s, out, i = word.lower(), '', 0
    keys = sorted(table, key=len, reverse=True)
    while i < len(s):
        for k in keys:
            if s.startswith(k, i):
                out += table[k]
                i += len(k)
                break
        else:
            raise ValueError(f'no rule for {s[i:]!r} in {word!r}')
    return out[:1].upper() + out[1:]


def decline(word, gender, case):
    """ the BIOS_RU notes (not in this repository) 1.1: masculine on a consonant -- gen -а, dat -у; feminine on -а -- gen -ы, dat -е; others do not decline.
    case: 'nom' | 'gen' | 'dat'. (й and ь endings count as 'others' -- executor's reading, recorded.) """
    if case == 'nom':
        return word
    if gender == 'm' and word[-1:].lower() in CONSONANTS:
        return word + ('а' if case == 'gen' else 'у')
    if gender == 'f' and word[-1:].lower() == 'а':
        return word[:-1] + ('ы' if case == 'gen' else 'е')
    return word


def _split(value, suffixes, sep):
    for s in sorted(suffixes, key=len, reverse=True):
        if sep == '' and value.endswith(s):
            return value[:-len(s)], s
        if sep == ' ' and value.endswith(' ' + s):
            return value[:-len(s) - 1], s
    raise ValueError(value)


def build(seed=1):
    tr, sf = load_rules()
    w = build_world(seed)
    stems = list(w.first) + list(w.middle) + list(w.last)
    values = {}
    for group, pool, sufs, sep in (('city', w.cities, CITY_SUFFIXES, ''), ('major', w.majors, MAJOR_SUFFIXES, ''),
                                   ('university', w.universities, UNI_SUFFIXES, ' '),
                                   ('employer', w.employers, EMPLOYER_SUFFIXES, ' ')):
        d = {}
        for v in pool:
            stem, suf = _split(v, sufs, sep)
            stems.append(stem)
            rs = translit(stem, tr)
            d[v] = rs + sf[group][suf] if sep == '' else sf[group][suf] + ' ' + rs
        assert len(set(d.values())) == len(d), f'{group}: Russian values collide'
        values[group] = d
    ru = {s: translit(s, tr) for s in stems}
    assert len(set(ru.values())) == len(ru), 'the transliteration is not injective over the stems'
    first = {s: {'ru': ru[s], 'gender': 'f' if ru[s].endswith('а') else 'm'} for s in w.first}
    names = {s: ru[s] for s in list(w.middle) + list(w.last)}
    noms = set(ru.values())
    for r in noms:
        for g in ('m', 'f'):
            for case in ('gen', 'dat'):
                f = decline(r, g, case)
                assert f == r or f not in noms, f'declined {r!r} -> {f!r} is another stem'
    return first, names, values


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args(argv)
    first, names, values = build(a.seed)
    for fn, obj in (('first_names.json', first), ('names_ru.json', names), ('values_ru.json', values)):
        with open(os.path.join(DATA, fn), 'w') as f:
            json.dump({'_seed': a.seed, **obj}, f, ensure_ascii=False, indent=0, sort_keys=True)
    nf = sum(v['gender'] == 'f' for v in first.values())
    print(f"first names {len(first)} (женского рода {nf}), middle + last {len(names)}, values "
          + ', '.join(f'{k} {len(v)}' for k, v in values.items()))
    return 0


if __name__ == '__main__':
    sys.exit(main())
