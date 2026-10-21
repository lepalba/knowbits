"""
Step 4 (the INDEX notes (not in this repository) section 2): the swap of the FULL-NAME ROWS of the index memory, on biographies and on
questions -- does the fact come from X's rows or from the text?

The full-name rows of X are the rows of the admitted n-grams lying inside X's name and spanning more than
one of its words (the whole name for a three-token name, and the cross-word n-grams): they identify the
combination of words, i.e. the person. Single-word n-grams (first, middle, last name) are shared with
namesakes and are not swapped. Y is a random bio-only person != X whose name has the same token length
AND the same tokens per word (seed 1), so that X's n-grams at (offset, n) align one to one with Y's;
during the read every candidate row of X's set is replaced by Y's row at the same (offset, n), in X's
documents only (per batch row, IndexMemory.remap = (src, dst)).

  biographies: 2000 bio-only X (the recall subsample, seed 7), the probe biography of section 3.1 cut at
               the read point of each attribute, greedy continuation;
  questions:   for each X and each question type, a question with X first and a random bio-only partner
               Z (seed 2), cut after "<X's name>:" -- the next value is X's year / work city / birth city.
Each continuation: `row` (Y's value), `text` (X's), `other` (a third value), `invalid`; pairs where X and
Y share the value are counted apart.

    python eval/swap_index_row.py out/s4_Iatt_N80k_s1 --data $KNOWBITS_DATA_ROOT/bios/N80000_s1

Written atomically to swap_index_row.json (one key per checkpoint) in the run directory.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.bios.compose import QTYPES, question_text      # noqa: E402
from data.bios.index_build import _word_index             # noqa: E402
from data.bios.loader import BiosData                     # noqa: E402
from eval import latent_probe as lp                       # noqa: E402
from eval.by_passes import write_atomic                   # noqa: E402
from eval.invariance import load                          # noqa: E402
from eval.knowbits import ATTRS, BitsEvaluator            # noqa: E402
from eval.swap_address import classify                    # noqa: E402
from textindex import NMAX, pack                          # noqa: E402

Q_ATTR = {'older': 'year', 'same_city': 'work_city', 'same_birth': 'birth_city'}


def segmentation(data, i):
    wi = _word_index(data.tok, data.name_ids[i])
    return tuple(wi.count(w) for w in range(max(wi) + 1))


def full_name_slots(data, i, all_rows=False):
    """ [(offset, n)] of the n-grams inside the name of i that span more than one word; all_rows -- every n-gram inside the
    name (full name, parts, cross-word: diagnostic (a) of 10.10) """
    ids = data.name_ids[i].tolist()
    wi = _word_index(data.tok, ids)
    return [(s, n) for s in range(len(ids)) for n in range(1, NMAX + 1)
            if s + n <= len(ids) and (all_rows or wi[s] != wi[s + n - 1])]


def partners(data, xs, pool, seed=1):
    """ X -> Y: a random bio-only person != X with the same tokens per word of the name """
    rng = np.random.default_rng(seed)
    by_seg = {}
    for j in pool:
        by_seg.setdefault(segmentation(data, j), []).append(j)
    out = {}
    for i in xs:
        cand = by_seg.get(segmentation(data, i), [])
        if len(cand) < 2:
            continue
        while True:
            j = cand[int(rng.integers(len(cand)))]
            if j != i:
                out[i] = j
                break
    return out


def row_of(mem, codes):
    c = torch.tensor(codes, dtype=torch.long)
    at = torch.searchsorted(mem.codes.cpu(), c).clamp_max(mem.slots - 1)
    hit = mem.codes.cpu()[at] == c
    return torch.where(hit, at, torch.full_like(at, -1)).tolist()


def swap_map(mem, data, x, y, all_rows=False):
    """ (src rows, dst rows) for X -> Y over X's full-name slots; pairs with an unadmitted key dropped. A row shared by X and
    Y (a common name part) maps onto itself. """
    V = data.vocab_size
    nx, ny = data.name_ids[x].tolist(), data.name_ids[y].tolist()
    slots = full_name_slots(data, x, all_rows)
    src = row_of(mem, [pack(nx[s:s + n], V) for s, n in slots])
    dst = row_of(mem, [pack(ny[s:s + n], V) for s, n in slots])
    keep = [(a, b) for a, b in zip(src, dst) if a >= 0 and b >= 0]
    return [a for a, _ in keep], [b for _, b in keep], len(slots) - len(keep)


@torch.no_grad()
def greedy_swapped(model, prompts, maps, n_new, device):
    mem = model.memory
    K = max(1, max(len(s) for s, _ in maps))
    src = torch.full((len(prompts), K), -2, dtype=torch.long)
    dst = torch.full((len(prompts), K), -2, dtype=torch.long)
    for r, (s, d) in enumerate(maps):
        src[r, :len(s)] = torch.tensor(s, dtype=torch.long)
        dst[r, :len(d)] = torch.tensor(d, dtype=torch.long)
    x = torch.tensor(prompts, dtype=torch.long, device=device)
    width = x.shape[1]
    mem.remap = (src, dst)
    try:
        for _ in range(n_new):
            logits, _ = model(x)
            x = torch.cat([x, logits[:, -1, :].argmax(-1, keepdim=True)], dim=1)
    finally:
        mem.remap = None
    return x[:, width:].tolist()


def _tally(c, text, vx, vy, values):
    if vx == vy:
        c['same'] += 1
        c['same_hit'] += text == vx
    else:
        k = classify(text, vx, vy, values)
        c['row' if k == 'addr' else k] += 1


def _new():
    return dict.fromkeys(('row', 'text', 'other', 'invalid'), 0) | {'same': 0, 'same_hit': 0}


def run_bios(model, data, xs, pairs, maps, device, batch_size, max_len):
    values = {a: {p.values[a] for p in data.people} for a in ATTRS}
    out = {}
    for a in ATTRS:
        c, by_len = _new(), {}
        for i in xs:
            ids, read, _ = lp.bio(data, i, lp.plan_of(i, 1))
            by_len.setdefault(read[a] + 1, []).append((i, ids[:read[a] + 1]))
        for _, group in sorted(by_len.items()):
            for s in range(0, len(group), batch_size):
                chunk = group[s:s + batch_size]
                gen = greedy_swapped(model, [p for _, p in chunk], [maps[i] for i, _ in chunk],
                                     max_len[a] + 1, device)
                for (i, _), g in zip(chunk, gen):
                    text = data.tok.decode(g).split('.')[0].strip()
                    _tally(c, text, data.people[i].values[a], data.people[pairs[i]].values[a], values[a])
        out[a] = c
    return out


def _qvalue(p, attr):
    return p.values['birth_date'].rsplit(' ', 1)[1] if attr == 'year' else p.values[attr]


def run_questions(model, data, xs, pairs, maps, pool, device, batch_size, seed=2):
    rng = np.random.default_rng(seed)
    tok, out = data.tok, {}
    for qt in QTYPES:
        attr = Q_ATTR[qt]
        values = {_qvalue(p, attr) for p in data.people}
        c, by_len = _new(), {}
        for i in xs:
            while True:
                z = pool[int(rng.integers(len(pool)))]
                if z not in (i, pairs[i]):
                    break
            q, _ = question_text(qt, data.people[i], data.people[z])
            ids = [tok.eot_id] + list(tok.encode_chunk(q + f' {data.people[i].name}:'))
            by_len.setdefault(len(ids), []).append((i, ids))
        n_new = max(len(tok.encode_chunk(' ' + v + '.')) for v in values) + 1
        for _, group in sorted(by_len.items()):
            for s in range(0, len(group), batch_size):
                chunk = group[s:s + batch_size]
                gen = greedy_swapped(model, [p for _, p in chunk], [maps[i] for i, _ in chunk], n_new, device)
                for (i, _), g in zip(chunk, gen):
                    text = tok.decode(g).split('.')[0].strip()
                    _tally(c, text, _qvalue(data.people[i], attr), _qvalue(data.people[pairs[i]], attr), values)
        out[qt] = c
    return out


def shares(c):
    n = sum(c[k] for k in ('row', 'text', 'other', 'invalid'))
    return {k: c[k] / max(1, n) for k in ('row', 'text', 'other', 'invalid')} | {'n': n}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--data', required=True)
    ap.add_argument('--ckpt', default='ckpt.pt')
    ap.add_argument('--persons', type=int, default=2000)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--seed', type=int, default=1, help='choice of Y')
    ap.add_argument('--all', action='store_true', help='swap ALL rows of the name (full, parts, cross-word)')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args(argv)

    t0 = time.time()
    model, at = load(os.path.join(a.run_dir, a.ckpt), a.device)
    assert getattr(model.memory, 'key', None) == 'index', 'arms I-sum, I-att only'
    data = BiosData(a.data, block_size=model.config.block_size)
    people = np.load(os.path.join(a.data, 'bio_only.npy')).tolist()
    ev = BitsEvaluator(data, population=people, subsample=a.persons)
    pairs = partners(data, ev.subsample, ev.population, a.seed)
    xs = sorted(pairs)
    maps, dropped, n_slots = {}, 0, 0
    for i in xs:
        s, d, k = swap_map(model.memory, data, i, pairs[i], a.all)
        maps[i] = (s, d)
        dropped += k
        n_slots += len(s)
    bios = run_bios(model, data, xs, pairs, maps, a.device, a.batch_size, ev.max_value_len)
    qs = run_questions(model, data, xs, pairs, maps, ev.population, a.device, a.batch_size)
    tot = lambda cs: {k: sum(c[k] for c in cs.values()) for k in _new()}
    res = {'ckpt': a.ckpt, 'at_iter': at, 'n_persons': len(xs), 'all_name_rows': bool(a.all),
           'n_no_partner': len(ev.subsample) - len(xs), 'y_seed': a.seed,
           'rows_swapped_per_person': n_slots / max(1, len(xs)), 'pairs_dropped_unadmitted': dropped,
           'bio': {'all': shares(tot(bios)), 'by_attr': {k: shares(c) | {'same': c['same']} for k, c in bios.items()}},
           'question': {'all': shares(tot(qs)), 'by_type': {k: shares(c) | {'same': c['same']} for k, c in qs.items()}},
           'seconds': round(time.time() - t0, 1)}
    path = os.path.join(a.run_dir, 'swap_index_row.json')
    stored = json.load(open(path)) if os.path.exists(path) else {}
    stored[a.ckpt + ('#all' if a.all else '')] = res
    write_atomic(path, stored)
    name = os.path.basename(os.path.normpath(a.run_dir))
    for part, key in (('bio', 'by_attr'), ('question', 'by_type')):
        for k, m in res[part][key].items():
            print(f"   {part:<8} {k:<12} строка {100 * m['row']:5.1f}  текст {100 * m['text']:5.1f}  "
                  f"иное {100 * m['other']:5.1f}  невал. {100 * m['invalid']:5.1f}  (n {m['n']}, совпад. {m['same']})")
    b, q = res['bio']['all'], res['question']['all']
    print(f"{name} {a.ckpt} (iter {at}): по {'всем строкам имени' if a.all else 'строке полного имени'} — биографии {100 * b['row']:.1f} % (текст "
          f"{100 * b['text']:.1f}), вопросы {100 * q['row']:.1f} % (текст {100 * q['text']:.1f}); строк на человека "
          f"{res['rows_swapped_per_person']:.2f} [{res['seconds']} с]")
    return 0


if __name__ == '__main__':
    sys.exit(main())
