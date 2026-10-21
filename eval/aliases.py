"""
Step 4′ (the INDEX notes (not in this repository) section 4): aliases and homonyms on an index-memory checkpoint, without training. Set-up recorded in the
journal on 10.10 before the count.

Pool -- the 2 000 bio-only people of the section-3.1 probe (seed 7). Questions -- the three types of the stand (older / same_city /
same_birth) in the format of eval_pairs, κ by eval/compose.evaluate unchanged.

  aliases:  the name in the question AND in the answer replaced by one form -- last name only, first name only, initial + last name
            ("K Smith" -- without the period: eval/compose.split_answer cuts the answer on '. '); pairs only of people whose form is unambiguous in the pool; control -- the same pairs with full names.
  homonyms: pairs of pool people with the same last name against pairs with different last names (full names).
Next to κ: the number of candidates at the answer point of the first person ("<name>:") and the share of candidates of class
"full name" (generator classes, record only).

    python eval/aliases.py out/s4_Isum_N80k_s1 --data $KNOWBITS_DATA_ROOT/bios/N80000_s1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from analysis.p3_gate import kappa                         # noqa: E402
from data.bios.compose import QTYPES, question_text, year_of  # noqa: E402
from data.bios.loader import BiosData                      # noqa: E402
from data.bios.tokenizer import BPETokenizer, path_in      # noqa: E402
from eval import compose                                   # noqa: E402
from eval.by_passes import write_atomic                    # noqa: E402
from eval.invariance import load                           # noqa: E402
from eval.knowbits import BitsEvaluator                    # noqa: E402

FORMS = {'full': lambda p: p.name, 'last': lambda p: p.last, 'first': lambda p: p.first,
         'initial_last': lambda p: f"{p.first[0]} {p.last}"}   # no period: the answer format is split on '. '
CITY = {'same_city': 'work_city', 'same_birth': 'birth_city'}


def unambiguous(people, pool, form):
    names = [FORMS[form](people[i]) for i in pool]
    count = {}
    for n in names:
        count[n] = count.get(n, 0) + 1
    return [i for i, n in zip(pool, names) if count[n] == 1]


def ok_pair(people, i, j, qt, form):
    if i == j:
        return False
    if qt == 'older':
        a, b = FORMS[form](people[i]).split()[0], FORMS[form](people[j]).split()[0]
        if year_of(people[i]) == year_of(people[j]) or a == b:
            return False
    return True


def sample_pairs(people, elig, n, rng, form, same_last=None):
    """ up to n (i, j, qtype); half of the city types from people sharing that city (as compose does); same_last: True --
    only pairs with the same last name, False -- only different, None -- any """
    out, tries = [], 0
    by_city = {k: {} for k in CITY}
    for i in elig:
        for qt, attr in CITY.items():
            by_city[qt].setdefault(people[i].values[attr], []).append(i)
    by_last = {}
    for i in elig:
        by_last.setdefault(people[i].last, []).append(i)
    homo = [g for g in by_last.values() if len(g) >= 2]
    while len(out) < n and tries < 50 * n:
        tries += 1
        qt = QTYPES[int(rng.integers(len(QTYPES)))]
        if same_last:
            g = homo[int(rng.integers(len(homo)))]
            i, j = (g[k] for k in rng.choice(len(g), 2, replace=False))
        elif qt in CITY and rng.random() < 0.5:
            groups = [g for g in by_city[qt].values() if len(g) >= 2]
            g = groups[int(rng.integers(len(groups)))]
            i, j = (g[k] for k in rng.choice(len(g), 2, replace=False))
        else:
            i, j = (elig[k] for k in rng.choice(len(elig), 2, replace=False))
        if same_last is False and people[i].last == people[j].last:
            continue
        if ok_pair(people, i, j, qt, form):
            out.append((int(i), int(j), qt))
    return out


def rows_for(people, triples, form):
    rows = []
    for i, j, qt in triples:
        a = SimpleNamespace(name=FORMS[form](people[i]), values=people[i].values)
        b = SimpleNamespace(name=FORMS[form](people[j]), values=people[j].values)
        q, ans = question_text(qt, a, b)
        rows.append({'q': q, 'a': ans, 'type': qt, 'i': i, 'j': j})
    return rows


@torch.no_grad()
def candidates_at(model, tok, rows):
    """ mean number of candidates at '<first name form>:' and the share of class full name (0) among them """
    mem = model.memory
    n_c, share = [], []
    for r in rows[:300]:
        first = r['a'].split(':')[0]
        ids = [tok.eot_id] + list(tok.encode_chunk(r['q'] + first + ':'))
        rows_, mask = mem.candidates(torch.tensor([ids]))
        cand = rows_[0][mask[0, -1]]
        n_c.append(len(cand))
        share.append(float((mem.row_class[cand] == 0).float().mean()) if len(cand) else 0.0)
    return float(np.mean(n_c)), float(np.mean(share))


@torch.no_grad()
def fact_at(model, tok, rows, people, device, batch=64):
    """ Executor's addition (10.10, after the dump): the answer prefix up to '<first person form>:' is given, the model writes
    the fact; exact match with the first person's value (year / work city / birth city). The plain κ fails by format: the model
    expands an alias into an invented full name, and the choice of `older` compares the first word of the winner. """
    want_attr = {'older': None, 'same_city': 'work_city', 'same_birth': 'birth_city'}
    ok = n = 0
    by_len = {}
    for r in rows:
        first = r['a'].split(':')[0]
        ids = [tok.eot_id] + list(tok.encode_chunk(r['q'] + first + ':'))
        p = people[r['i']]
        v = str(year_of(p)) if r['type'] == 'older' else p.values[want_attr[r['type']]]
        by_len.setdefault(len(ids), []).append((ids, v))
    for _, group in by_len.items():
        for s in range(0, len(group), batch):
            ch = group[s:s + batch]
            x = torch.tensor([i for i, _ in ch], dtype=torch.long, device=device)
            w = x.shape[1]
            for _ in range(8):
                logits, _ = model(x)
                x = torch.cat([x, logits[:, -1, :].argmax(-1, keepdim=True)], dim=1)
            for (ids, v), g in zip(ch, x[:, w:].tolist()):
                ok += tok.decode(g).split('.')[0].strip() == v
                n += 1
    return ok / max(1, n)


def score(model, tok, rows, device, people=None):
    rep = compose.evaluate(model, rows, tok, device, batch_size=64)
    nc, sh = candidates_at(model, tok, rows)
    out = {'n': rep['n'], 'kappa': kappa(rep['choice_accuracy']), 'facts': rep['facts_accuracy'],
           'by_type': {t: kappa(b['choice_accuracy']) for t, b in rep['by_type'].items() if b['n']},
           'n_cand': nc, 'share_full_name': sh}
    if people is not None:
        out['fact_at_name'] = fact_at(model, tok, rows, people, device)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--data', required=True)
    ap.add_argument('--ckpt', default='ckpt.pt')
    ap.add_argument('--pairs', type=int, default=1000)
    ap.add_argument('--persons', type=int, default=2000)
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args(argv)
    t0 = time.time()
    model, at = load(os.path.join(a.run_dir, a.ckpt), a.device)
    assert getattr(model.memory, 'key', None) == 'index'
    data = BiosData(a.data)
    tok = BPETokenizer.load(path_in(a.data))
    people = data.people
    bio = np.load(os.path.join(a.data, 'bio_only.npy')).tolist()
    pool = BitsEvaluator(data, population=bio, subsample=a.persons).subsample
    rng = np.random.default_rng(11)
    res = {'ckpt': a.ckpt, 'at_iter': at, 'pool': len(pool), 'aliases': {}, 'homonyms': {}}
    for form in ('last', 'first', 'initial_last'):
        elig = unambiguous(people, pool, form)
        if len(elig) < 2:
            res['aliases'][form] = {'unambiguous': len(elig)}
            print(f"{form:<13} однозначных в пуле {len(elig)} — пар нет", flush=True)
            continue
        triples = sample_pairs(people, elig, a.pairs, rng, form)
        r_alias = score(model, tok, rows_for(people, triples, form), a.device, people)
        r_full = score(model, tok, rows_for(people, triples, 'full'), a.device, people)
        res['aliases'][form] = {'unambiguous': len(elig), 'alias': r_alias, 'control_full': r_full}
        print(f"{form:<13} однозначных {len(elig):>4}, пар {r_alias['n']:>4}: κ {100 * r_alias['kappa']:5.1f} (полное имя на тех же "
              f"парах {100 * r_full['kappa']:5.1f}); кандидатов {r_alias['n_cand']:.1f} (полное {r_full['n_cand']:.1f}), "
              f"доля класса «полное имя» {r_alias['share_full_name']:.2f} (полное {r_full['share_full_name']:.2f}); факт после «форма:» "
              f"{100 * r_alias['fact_at_name']:.1f} % (полное {100 * r_full['fact_at_name']:.1f} %)", flush=True)
    for name, same in (('same_last', True), ('different_last', False)):
        triples = sample_pairs(people, pool, a.pairs, rng, 'full', same_last=same)
        r = score(model, tok, rows_for(people, triples, 'full'), a.device, people)
        res['homonyms'][name] = r
        print(f"{name:<15} пар {r['n']:>4}: κ {100 * r['kappa']:5.1f} ({', '.join(f'{t} {100 * v:.1f}' for t, v in r['by_type'].items())}); "
              f"кандидатов {r['n_cand']:.1f}; факт после «имя:» {100 * r['fact_at_name']:.1f} %", flush=True)
    res['seconds'] = round(time.time() - t0, 1)
    path = os.path.join(a.run_dir, 'aliases.json')
    stored = json.load(open(path)) if os.path.exists(path) else {}
    stored[a.ckpt] = res
    write_atomic(path, stored)
    return 0


if __name__ == '__main__':
    sys.exit(main())
