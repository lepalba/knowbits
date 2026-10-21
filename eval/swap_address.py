"""
Address swap test of the memory table (owner's decision of 02.10; replaces condition 2 of the
step-3 unlock conditions of 01.10).

For 2000 bio-only people X (the fixed recall subsample) and every attribute a, the canonical
prompt about X is answered while the table's contribution at EVERY position -- prompt and
generated tokens alike -- is the one computed for a random other person Y:

    R6' (key 'name')  -- the key is Y's name code; the gate still sees X's hidden state;
    C, C′ (key 'person', phase 3.5) -- the row is Y's (its id); the gate sees X's hidden state;
    R4' (key 'ngram') -- the contribution α·v is taken from Y's document at the same positions
                         (gate included), Y's document being Y's prompt followed by the same
                         continuation as X's.

Y has a name of the same token length as X, so the two prompts align position by position. One
Y per X, the same for all attributes and all runs (seeded). Each answer is classified:

    addr     -- the value of Y      ("by address": the fact came through the table)
    text     -- the value of X      ("by text": the weights read the name in the prompt)
    other    -- the value of a third person (valid in form, neither of the two)
    invalid  -- no person's value

Pairs where X and Y share the value of a are not classifiable and are counted apart (`same`).

    python eval/swap_address.py out/rv_R6p_s1_lr1.5e-3 --data $KNOWBITS_DATA_ROOT/bios/N20000_s1

Mechanics: X's and Y's sequences go through the model as one doubled batch; the module's input
(R6') or output (R4') of the Y half is copied into the X half, and only the X half's logits
choose the next token, which is appended to both halves. Written atomically to swap_address.json.
Evaluation only.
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

from data.bios.loader import BiosData                    # noqa: E402
from eval import compose                                 # noqa: E402
from eval.ablate_memory import load                      # noqa: E402
from eval.knowbits import ATTRS, BitsEvaluator           # noqa: E402

KINDS = ('addr', 'text', 'other', 'invalid')


def partners(name_ids, people, pool, seed=1):
    """ For each X in `people` a random Y != X from `pool` with a name of the same length; an X
    whose name length nobody else in the pool has gets no partner and is left out (counted). """
    by_len = {}
    for j in pool:
        by_len.setdefault(len(name_ids[j]), []).append(j)
    g = np.random.default_rng(seed)
    out = {}
    for i in people:
        cands = by_len.get(len(name_ids[i]), [])
        if len(cands) - (i in cands) < 1:
            continue
        while True:
            j = int(cands[g.integers(len(cands))])
            if j != i:
                break
        out[i] = j
    return out


def swap_table(model):
    """ Patch the memory so that in a doubled batch (X half, then Y half) the X half gets Y's
    table: the key for the oracle name key, the whole contribution for the n-gram key.
    Returns a function that undoes the patch. """
    mem = model.memory
    if mem.key == 'person':                 # phase 3.5, arms C, C′: the row id is Y's
        orig = mem.person_rows

        def person_rows(idx):
            ids, valid = orig(idx)
            B = idx.shape[0] // 2
            return torch.cat([ids[B:], ids[B:]]), torch.cat([valid[B:], valid[B:]])
        mem.person_rows = person_rows
        return lambda: delattr(mem, 'person_rows')
    if mem.key == 'name':
        orig = mem.name_rows

        def name_rows(idx):
            rows, valid = orig(idx)
            B = idx.shape[0] // 2
            return torch.cat([rows[B:], rows[B:]]), torch.cat([valid[B:], valid[B:]])
        mem.name_rows = name_rows
        return lambda: delattr(mem, 'name_rows')
    orig = mem.forward

    def fwd(h, idx, it=0):
        m = orig(h, idx, it) - h
        B = h.shape[0] // 2
        return h + torch.cat([m[B:], m[B:]])
    mem.forward = fwd
    return lambda: delattr(mem, 'forward')


@torch.no_grad()
def swapped_greedy(model, xs, ys, n_new, device):
    """ xs, ys: equal-length prompt lists, row by row of equal length. Greedy continuation of
    each X, the next token chosen by the X half and appended to both halves. """
    B = len(xs)
    x = torch.tensor(xs + ys, dtype=torch.long, device=device)
    width = x.shape[1]
    for _ in range(n_new):
        logits, _ = model(x)
        nxt = logits[:B, -1, :].argmax(dim=-1, keepdim=True)
        x = torch.cat([x, torch.cat([nxt, nxt])], dim=1)
    return x[:B, width:].tolist()


def classify(text, vx, vy, values):
    if text == vy:
        return 'addr'
    if text == vx:
        return 'text'
    return 'other' if text in values else 'invalid'


@torch.no_grad()
def run(model, ev, data, pairs, device, batch_size):
    """ -> per attribute: counts of KINDS on classifiable pairs, `same` and `same_hit`. """
    values = {a: {p.values[a] for p in data.people} for a in ATTRS}
    xs_all = sorted(pairs)
    out = {}
    undo = swap_table(model)
    try:
        for a in ATTRS:
            c = dict.fromkeys(KINDS, 0) | {'same': 0, 'same_hit': 0}
            by_len = {}
            for i in xs_all:
                by_len.setdefault(len(ev.prompt(i, a)), []).append(i)
            for _, group in sorted(by_len.items()):
                for s in range(0, len(group), batch_size):
                    chunk = group[s:s + batch_size]
                    gen = swapped_greedy(model, [ev.prompt(i, a) for i in chunk],
                                         [ev.prompt(pairs[i], a) for i in chunk],
                                         ev.max_value_len[a] + 1, device)
                    for i, g in zip(chunk, gen):
                        text = data.tok.decode(g).split('.')[0].strip()
                        vx, vy = data.people[i].values[a], data.people[pairs[i]].values[a]
                        if vx == vy:
                            c['same'] += 1
                            c['same_hit'] += text == vx
                        else:
                            c[classify(text, vx, vy, values[a])] += 1
            out[a] = c
    finally:
        undo()
    return out


def shares(c):
    n = sum(c[k] for k in KINDS)
    return {k: c[k] / n for k in KINDS} | {'n': n}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--data', required=True)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--persons', type=int, default=2000)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--seed', type=int, default=1, help='choice of Y')
    a = ap.parse_args(argv)

    t0 = time.time()
    model, ckpt = load(a.run_dir, a.device)
    assert model.memory is not None, 'no memory in this model'
    data = BiosData(a.data, block_size=model.config.block_size)
    bio_path = os.path.join(a.data, 'bio_only.npy')
    people = np.load(bio_path).tolist() if os.path.exists(bio_path) else None
    ev = BitsEvaluator(data, device=a.device, population=people, subsample=a.persons)
    pairs = partners(data.name_ids, ev.subsample, ev.population, a.seed)
    counts = run(model, ev, data, pairs, a.device, a.batch_size)
    total = {k: sum(c[k] for c in counts.values()) for k in counts[ATTRS[0]]}

    out = {'run': os.path.basename(os.path.normpath(a.run_dir)), 'at_iter': ckpt.get('iter_num'),
           'T': model.config.loop_iters, 'key': model.memory.key, 'n_persons': len(pairs),
           'n_no_partner': len(ev.subsample) - len(pairs),
           'y_seed': a.seed, 'evaluator_sha': compose.evaluator_sha(),
           'all': shares(total) | {'same': total['same'], 'same_hit': total['same_hit']},
           'by_attr': {k: shares(c) | {'same': c['same'], 'same_hit': c['same_hit']}
                       for k, c in counts.items()},
           'seconds': round(time.time() - t0, 1)}
    path = os.path.join(a.run_dir, 'swap_address.json')
    with open(path + '.tmp', 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    os.replace(path + '.tmp', path)
    for k in ATTRS:
        m = out['by_attr'][k]
        print(f"   {k:<12} адрес {100 * m['addr']:5.1f}  текст {100 * m['text']:5.1f}  "
              f"иное {100 * m['other']:5.1f}  невал. {100 * m['invalid']:5.1f}  "
              f"(n {m['n']}, совпад. {m['same']})")
    m = out['all']
    print(f"{out['run']} T={out['T']} ключ {out['key']}: адрес {100 * m['addr']:.1f} %, текст "
          f"{100 * m['text']:.1f} %, иное {100 * m['other']:.1f} %, невалидно "
          f"{100 * m['invalid']:.1f} % (n {m['n']}, {out['seconds']} с)")
    return 0


if __name__ == '__main__':
    sys.exit(main())
