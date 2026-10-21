"""
Step 6 (the BIOS_RU notes (not in this repository) 3.2, section 7 item 4): the stem-miss table BEFORE the run -- for every Russian name word of the stand
and each of its generated oblique forms (genitive, dative; the declension rule of data/bios_ru/lang.py), does the analyzer map the
form to the same key as the nominative? And collisions: two different nominatives -> one key. Analyzers: pymorphy3 (lemma,
normal_form of the most probable parse; pymorphy2 does not install on Python 3.12 -- pymorphy3 is its maintained fork, same
dictionaries) and the Snowball Russian stemmer.

    uv run --extra ru python data/bios_ru/stem_table.py data/bios/N80000_s1        # -> data/bios_ru/data/stem_table.json
"""

from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from data.bios_ru import lang                                                 # noqa: E402
from data.bios.generate import load_people                               # noqa: E402


def analyzers():
    import pymorphy3
    import snowballstemmer
    m = pymorphy3.MorphAnalyzer()
    st = snowballstemmer.stemmer('russian')
    return {'pymorphy3': lambda w: m.parse(w.lower())[0].normal_form,
            'snowball': lambda w: st.stemWord(w.lower())}


def forms_in_stand(people):
    """ (nominative, oblique form, case) of every name word as the stand declines it, deduplicated """
    out = set()
    for p in people:
        for word, g in lang.name_words(p):
            for case in ('gen', 'dat'):
                out.add((word, lang.decline(word, g, case), case))
    return sorted(out)


def table(people):
    an = analyzers()
    forms = forms_in_stand(people)
    noms = sorted({n for n, _, _ in forms})
    rep = {'name_words': len(noms), 'forms': len(forms),
           'declined_forms': sum(f != n for n, f, _ in forms)}
    for name, fn in an.items():
        key = {n: fn(n) for n in noms}
        miss = [(n, f, c) for n, f, c in forms if f != n and fn(f) != key[n]]
        coll = {}
        for n in noms:
            coll.setdefault(key[n], []).append(n)
        groups = [v for v in coll.values() if len(v) > 1]
        rep[name] = {'miss': len(miss), 'miss_share_of_declined': len(miss) / max(1, rep['declined_forms']),
                     'miss_by_case': {c: sum(1 for _, _, cc in miss if cc == c) for c in ('gen', 'dat')},
                     'collision_groups': len(groups), 'collision_words': sum(len(g) for g in groups),
                     'collision_share': sum(len(g) for g in groups) / len(noms), 'examples_miss': miss[:8],
                     'examples_collision': groups[:5]}
    return rep


if __name__ == '__main__':
    people, _ = load_people(sys.argv[1])
    rep = table(people)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'stem_table.json'), 'w') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if not kk.startswith('ex')}
                      for k, v in rep.items()}, ensure_ascii=False, indent=1))
