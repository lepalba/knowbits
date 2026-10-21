"""
Step 4 (the INDEX notes (not in this repository) section 2, owner's note of 08.10): REVERSE questions -- "Who was born in {city} on
{date}?" with the full name as the answer. On the I-att / I-sum checkpoints (trained on forward questions
only) this is an evaluation for the record, with the expectation ≈ 0 (Allen-Zhu, Physics of LMs 3.2:
reverse search does not work without training on it). The format and the set of (city, date) pairs are
built so that the same rows can go into a training pool later (arm I-att-rev in TASKS -- not run): the
rows have the fields of data/bios/compose.py ('q', 'a', 'type', 'i', 'j'), and q + a is the document.

Only people whose (birth city, birth date) is unique among ALL N people of the stand are asked about:
otherwise the answer is not determined. The biography generator and the forward question generator are
not touched.

    python data/bios/reverse.py $KNOWBITS_DATA_ROOT/bios/N80000_s1     # -> eval_reverse.jsonl (2000 bio-only)
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from data.bios.generate import load_people   # noqa: E402

QTYPE = 'reverse_birth'


def reverse_question_text(person):
    """ (question, answer): the answer is the full name, as the CoT answers of compose.py name people """
    return (f"Who was born in {person.values['birth_city']} on {person.values['birth_date']}?",
            f" {person.name}.")


def unique_key_people(people):
    """ indices of the people whose (birth city, birth date) no one else shares """
    count = {}
    for p in people:
        k = (p.values['birth_city'], p.values['birth_date'])
        count[k] = count.get(k, 0) + 1
    return [i for i, p in enumerate(people)
            if count[(p.values['birth_city'], p.values['birth_date'])] == 1]


def rows_for(people, idx):
    out = []
    for i in idx:
        q, a = reverse_question_text(people[i])
        out.append({'q': q, 'a': a, 'type': QTYPE, 'i': int(i), 'j': None, 'city': None})
    return out


def eval_people(data_dir, n=2000, seed=7):
    """ the recall subsample of BitsEvaluator (bio-only, seed 7), restricted to unique (city, date) """
    people, _ = load_people(data_dir)
    bio = np.load(os.path.join(data_dir, 'bio_only.npy')).tolist()
    import torch
    g = torch.Generator().manual_seed(seed)
    pick = torch.randperm(len(bio), generator=g)[:min(n, len(bio))].sort().values.tolist()
    sub = [bio[k] for k in pick]
    uniq = set(unique_key_people(people))
    return people, [i for i in sub if i in uniq], len(sub)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('data_dir')
    ap.add_argument('--persons', type=int, default=2000)
    a = ap.parse_args(argv)
    people, idx, n_sub = eval_people(a.data_dir, a.persons)
    rows = rows_for(people, idx)
    path = os.path.join(a.data_dir, 'eval_reverse.jsonl')
    with open(path, 'w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f"{path}: {len(rows)} вопросов ({n_sub - len(rows)} из {n_sub} исключены: (город, дата) не уникальна)")
    return 0


if __name__ == '__main__':
    sys.exit(main())
