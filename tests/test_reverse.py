"""
Step 4 (the INDEX notes (not in this repository) section 2): reverse questions -- format usable for training, (city, date) unique.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.bios.reverse import reverse_question_text, rows_for, unique_key_people  # noqa: E402


def test_unique_pairs_exclude_shared_city_and_date(bios_data):
    people = bios_data.people
    keep = set(unique_key_people(people))
    for i, p in enumerate(people):
        same = [j for j, o in enumerate(people) if j != i and o.values['birth_city'] == p.values['birth_city']
                and o.values['birth_date'] == p.values['birth_date']]
        assert (i in keep) == (not same)


def test_rows_have_the_compose_fields_and_the_name_as_answer(bios_data):
    p = bios_data.people[3]
    q, a = reverse_question_text(p)
    assert p.values['birth_city'] in q and p.values['birth_date'] in q and q.endswith('?')
    assert a == f' {p.name}.'
    r = rows_for(bios_data.people, [3])[0]
    assert set(r) >= {'q', 'a', 'type', 'i', 'j'} and r['i'] == 3
    # the answer tokenizes into the name tokens of the loader, as in the forward questions
    ids = bios_data.tok.encode_chunk(r['q'] + r['a'])
    name = bios_data.name_ids[3].tolist()
    assert any(ids[k:k + len(name)] == name for k in range(len(ids)))
