"""
Step 6, diagnostic «the wrong language» (owner, the project log, 11.10 evening; expectation before the count: at f = 0 the share is >= 50 % of
«other», at f = 0.25 small). Record only, CPU.

(1) cross-language questions (bio-only pairs: EN people asked in Russian, RU people asked in English), types same_city (work_city)
    and same_birth (birth_city): every fact of the CoT answer (A and B, eval.compose.split_answer) is `right` (the person's value in
    the question's language), `other_lang` (the person's value in the OTHER language), or `other` (anything else); reported: the share
    of other_lang among the non-right facts, per attribute and direction.
(2) the same split for the row swap (the question form of eval_rows: X first, cut after "<X's name>:", all 6 name rows X -> Y): the
    continuation is `row` / `text` (Y's / X's value in the question's language) or else; among the else -- Y's value in the other
    language, X's value in the other language (record), other.

    python data/bios_ru/eval_lang.py out/s6_RU0_N80k_s1 --data $D/bios/N80000_s1_ru00 --device cpu
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from data.bios_ru import lang                                           # noqa: E402
from data.bios_ru.eval_rows import NameRows, partners                   # noqa: E402
from data.bios_ru.stand import EN, RU, BiosRuData, question             # noqa: E402
from eval.accum_check import load_model                                 # noqa: E402
from eval.by_passes import write_atomic                                 # noqa: E402
from eval.compose import split_answer                                   # noqa: E402
from eval.generate import greedy                                        # noqa: E402
from eval.swap_index_row import greedy_swapped                          # noqa: E402

ATTR_OF = {'same_city': 'work_city', 'same_birth': 'birth_city'}


def val(p, attr, language):
    return p.values[attr] if language == EN else lang.value_ru(p, attr)


def facts_split(model, d, device, n):
    out = {}
    for cls, ql, key in ((EN, RU, 'EN_ru'), (RU, EN, 'RU_en')):
        name = {EN: 'EN', RU: 'RU'}[cls]
        rows = [json.loads(x) for x in open(os.path.join(d.dir, f"eval_pairs_{name}_{'ru' if ql == RU else 'en'}.jsonl"))]
        rows = [r for r in rows if r['type'] in ATTR_OF][:n]
        prompts = [[d.eot] + list(d.tok.encode(r['q'])) for r in rows]
        gen, _ = greedy(model, prompts, d.tok, 60, device, 64)
        cell = {}
        for qt, attr in ATTR_OF.items():
            c = dict.fromkeys(('right', 'other_lang', 'other', 'unparsed'), 0)
            for r, g in zip(rows, gen):
                if r['type'] != qt:
                    continue
                facts, _ = split_answer(d.tok.decode(g))
                if facts is None:
                    c['unparsed'] += 2
                    continue
                for k, f in zip((r['i'], r['j']), facts):
                    p = d.people[k]
                    if f == val(p, attr, ql):
                        c['right'] += 1
                    elif f == val(p, attr, EN if ql == RU else RU):
                        c['other_lang'] += 1
                    else:
                        c['other'] += 1
            wrong = c['other_lang'] + c['other']
            c['share_other_lang_of_wrong'] = c['other_lang'] / wrong if wrong else None
            cell[attr] = c
        out[key] = cell
    return out


def swap_split(model, d, device, n, seed=1):
    pool = [int(i) for i in d.bio.tolist()]
    nr = NameRows(model, d)
    res = {}
    for cls, ql, key in ((EN, RU, 'EN_ru'), (RU, EN, 'RU_en')):
        people = [i for i in pool if int(d.lang[i]) == cls][:n]
        pairs = partners(d, people, pool, seed, r1=True)
        xs = sorted(pairs)
        maps = {}
        for i in xs:
            sx, sy = nr.slots(d.name_ids[i], True), nr.slots(d.name_ids[pairs[i]], True)
            keep = [(sx[k], sy[k]) for k in sorted(sx) if k in sy]
            maps[i] = ([u for u, _ in keep], [v for _, v in keep])
        rng = np.random.default_rng(2)
        P = d.people
        cell = {}
        for qt, attr in ATTR_OF.items():
            by_len = {}
            for i in xs:
                while True:
                    z = pool[int(rng.integers(len(pool)))]
                    if z not in (i, pairs[i]):
                        break
                q = question(P, i, z, qt, ql)[0]
                nm = P[i].name if ql == EN else lang.name_ru(P[i], 'nom')
                ids = [d.eot] + list(d.tok.encode(q + f' {nm}:'))
                by_len.setdefault(len(ids), []).append((i, ids))
            c = dict.fromkeys(('row', 'text', 'y_other_lang', 'x_other_lang', 'other', 'same'), 0)
            for _, group in sorted(by_len.items()):
                for s in range(0, len(group), 128):
                    ch = group[s:s + 128]
                    gen = greedy_swapped(model, [p for _, p in ch], [maps[i] for i, _ in ch], 12, device)
                    for (i, _), g in zip(ch, gen):
                        t = d.tok.decode(g).split('.')[0].strip()
                        vx, vy = val(P[i], attr, ql), val(P[pairs[i]], attr, ql)
                        if vx == vy:
                            c['same'] += 1
                        elif t == vy:
                            c['row'] += 1
                        elif t == vx:
                            c['text'] += 1
                        elif t == val(P[pairs[i]], attr, EN if ql == RU else RU):
                            c['y_other_lang'] += 1
                        elif t == val(P[i], attr, EN if ql == RU else RU):
                            c['x_other_lang'] += 1
                        else:
                            c['other'] += 1
            els = c['y_other_lang'] + c['x_other_lang'] + c['other']
            c['share_y_other_lang_of_else'] = c['y_other_lang'] / els if els else None
            c['share_x_other_lang_of_else'] = c['x_other_lang'] / els if els else None
            cell[attr] = c
        res[key] = cell
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--data', required=True)
    ap.add_argument('--ckpt', default='ckpt.pt')
    ap.add_argument('--n', type=int, default=5000)
    ap.add_argument('--n-swap', type=int, default=2000)
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args(argv)
    torch.set_num_threads(16)
    d = BiosRuData(a.data)
    model, ck = load_model(os.path.join(a.run_dir, a.ckpt), a.device)
    with torch.no_grad():
        res = {'ckpt': a.ckpt, 'at_iter': ck.get('iter_num'), 'facts': facts_split(model, d, a.device, a.n),
               'swap': swap_split(model, d, a.device, a.n_swap)}
    path = os.path.join(a.run_dir, 'eval_lang.json')
    stored = json.load(open(path)) if os.path.exists(path) else {}
    stored[a.ckpt] = res
    write_atomic(path, stored)
    for key, cell in res['facts'].items():
        for attr, c in cell.items():
            s = c['share_other_lang_of_wrong']
            print(f"   факты {key} {attr}: верно {c['right']}, другой язык {c['other_lang']}, иное {c['other']}, не разобрано {c['unparsed']}; "
                  f"доля другого языка среди неверных {'—' if s is None else f'{100 * s:.1f} %'}")
    for key, cell in res['swap'].items():
        for attr, c in cell.items():
            s = c['share_y_other_lang_of_else']
            print(f"   подмена {key} {attr}: Y {c['row']}, X {c['text']}, Y на другом языке {c['y_other_lang']}, X на другом {c['x_other_lang']}, "
                  f"иное {c['other']}; доля Y-другой-язык среди «иное» {'—' if s is None else f'{100 * s:.1f} %'}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
