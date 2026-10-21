"""
Phase 4a, the PHASE4 notes (not in this repository) section 4: the evaluations of a trained run by classes of exposures E (bio-only people).

    κ          the held-out pairs of the class (eval_pairs_<E>.jsonl, data/phase4/mix.py) by eval/compose.evaluate (the estimator of
               steps 4-6, unchanged) -> kappa of the person choice; by T = 1..4 for the record
    recall     the canonical prompt of the phase-0 estimator: EOT + name + the fixed piece of template 0 (opening, gender of the
               person) before the value; greedy; a hit if the continuation up to the period equals the value; per attribute, the
               worst and the mean -- on up to 2 000 bio-only people of the class (seed 7)

`model_eval` is the callable the estimators use (forward(x, targets=None, loop_iters=None) -> (logits, loss), with .config); for
the memory behind the bus it hands the rows of every call to the module (executables/python/train_p4.py, Eval).
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch

from analysis.p3_gate import kappa
from data.bios.generate import ATTRS, NAME_SLOT, VALUE_SLOT, sentence_skeleton
from data.phase4.stand import Stand
from data.phase4.tokenizer import P4Tokenizer
from eval.compose import evaluate
from eval.generate import greedy


def stand_of(mix_dir):
    info = json.load(open(os.path.join(mix_dir, 'mix.json')))
    return Stand(os.path.join(os.path.dirname(os.path.normpath(mix_dir)), info['stand']))


def canonical_prompt(tok, person, attr):
    parts = sentence_skeleton(attr, 0, True, person.gender)
    assert parts[0] is NAME_SLOT and parts[-2] is VALUE_SLOT
    head = ''.join(p for p in parts[1:-2])
    return [tok.eot_id] + tok.encode(' ' + person.name + head)


def recall(model_eval, tok, s, people, device, batch_size=64):
    out = {}
    for a in ATTRS:
        prompts = [canonical_prompt(tok, s.people[k], a) for k in people]
        n_new = max(len(tok.encode(' ' + s.people[k].values[a] + '.')) for k in people) + 1
        gen, _ = greedy(model_eval, prompts, tok, n_new, device, batch_size)
        hits = [tok.decode(g).split('<|endoftext|>')[0].split('.')[0].strip() == s.people[k].values[a] for g, k in zip(gen, people)]
        out[a] = float(np.mean(hits))
    return {'n': len(people), 'worst': min(out.values()), 'mean': float(np.mean(list(out.values()))), 'by_attr': out}


@torch.no_grad()
def evaluate_all(model_eval, model, mix_dir, tok_path, device, n_pairs=5000, n_recall=2000, loop_iters=(1, 2, 3, 4), swap=None,
                 n_swap=2000):
    """ swap: (keys, rows_fn) -- the row swap of section 4 for a run with memory """
    tok = P4Tokenizer(tok_path)
    s = stand_of(mix_dir)
    model.eval()
    res = {'by_class': {}}
    for e in s.classes():
        rows = [json.loads(x) for x in open(os.path.join(mix_dir, f'eval_pairs_{e}.jsonl'))][:n_pairs]
        rep = evaluate(model_eval, rows, tok, device, 32)
        cell = {'kappa': kappa(rep.get('choice_accuracy', rep['accuracy'])), 'n_pairs': rep['n'],
                'facts_accuracy': rep['facts_accuracy'], 'unparsed_rate': rep['unparsed_rate']}
        cell['kappa_by_T'] = {}
        for T in loop_iters:
            r = evaluate(model_eval, rows, tok, device, 32, loop_iters=T)
            cell['kappa_by_T'][str(T)] = kappa(r.get('choice_accuracy', r['accuracy']))
        bio = s.members(e, 'bio')
        pick = np.random.default_rng(7).permutation(len(bio))[:n_recall]
        cell['recall'] = recall(model_eval, tok, s, [int(bio[i]) for i in sorted(pick)], device)
        if swap is not None:
            keys, rows_fn = swap
            with torch.autocast('cuda' if str(device).startswith('cuda') else 'cpu', dtype=torch.bfloat16):
                cell['swap'] = swap_rows(model, keys, rows_fn, tok, s, [int(bio[i]) for i in sorted(pick)][:n_swap], device)
                if hasattr(keys, 'r1') and hasattr(keys, 'g'):     # arm M+G: R1 only and G only, for the record (500 people each)
                    for w_ in ('r1', 'g'):
                        cell[f'swap_{w_}'] = swap_rows(model, keys, rows_fn, tok, s, [int(bio[i]) for i in sorted(pick)][:min(n_swap, 500)],
                                                       device, which=w_)
        res['by_class'][str(e)] = cell
        print(f"E = {e}: κ {100 * cell['kappa']:.1f}; recall худший {100 * cell['recall']['worst']:.1f}, средний "
              f"{100 * cell['recall']['mean']:.1f}" + (f"; подмена: по строке {100 * cell['swap']['all']['row']:.1f}" if 'swap' in cell else ''),
              flush=True)
    model.train()
    return res


# ---------------------------------------------------------------- the row swap by classes E (section 4)

def name_slots(keys, tok, name_ids, follow):
    """ {(first word, n words): row} of the admitted R1 keys of a name -- events of the loader's key function on EOT + name + one
    following word (a key activates on the token after its last word; eval_rows.NameRows, validated on step 4) """
    from data.bios.index_build import _word_index
    ids = [int(t) for t in name_ids]
    L = len(ids)
    wi = _word_index(tok, ids)
    ev_row = keys.events(torch.tensor([[tok.eot_id] + ids + follow]))[0]
    out = {}
    for e, r in enumerate(ev_row[0].tolist()):
        if r < 0:
            continue
        t, n = divmod(e, keys.nmax)
        n += 1
        if not 2 <= t <= L + 1:
            continue
        end = wi[t - 2]
        if t <= L and wi[t - 1] == end:
            continue
        out[(end - n + 1, n)] = r
    return out


def engram_slots(keys, tok, name_ids):
    """ arm G (owner 13.10): {(offset, n): row} of EVERY BPE n-gram lying inside the name (n = 1..3, offset + n <= len) -- the "all name
    rows" of R0, as eval/swap_index_row.py of step 4 (all_rows); the row of an n-gram is its hash (data/phase4/engram.EngramKeys) """
    ids = [int(t) for t in name_ids]
    r = keys.rows_of(torch.tensor([[tok.eot_id] + ids]))[0]                  # (1 + L, nmax): the n-gram ending at position t
    return {(e - n + 1, n): int(r[e + 1, n - 1]) for e in range(len(ids)) for n in range(1, keys.nmax + 1) if e - n + 1 >= 0}


def name_segmentation(tok, name_ids):
    """ tokens per word of the name (step 4: Y must have the same, so that X's n-grams align with Y's at (offset, n)) """
    from data.bios.index_build import _word_index
    wi = _word_index(tok, [int(t) for t in name_ids])
    return tuple(int(c) for c in np.bincount(wi))


def probe_bio(tok, person, k, attr, seed=1):
    """ the probe biography of X (plan seed (seed, 2027, k, 0) as latent_probe.plan_of) cut at the value of `attr` """
    from data.bios.generate import bio_parts, sample_plan
    parts = bio_parts(person, sample_plan(np.random.default_rng([seed, 2027, int(k), 0])))
    vi = parts.index(' ' + person.values[attr])
    return [tok.eot_id] + tok.encode(''.join(parts[:vi]))


@torch.no_grad()
def swap_rows(model, keys, rows_fn, tok, s, people, device, seed=1, batch_size=64, which='all', records=None):
    """ all name rows of X replaced by Y's rows (same number of name words, a random bio-only person, seed 1) during the read; the
    continuation on X's probe biography: `row` (Y's value) / `text` (X's) / `other` / `invalid` per attribute. `records` (a list, diagnostic
    (ж) of 15.10): every classified continuation is appended as (attr, X, Y, text, kind) """
    from eval.swap_address import classify
    from data.phase4.loader import localize
    rng = np.random.default_rng(seed)
    pool = [int(i) for i in s.bio]
    engram = hasattr(keys, 'rows_of')                  # arm G: R0 n-gram rows, Y by the tokens per word of the name (step 4)
    combined = hasattr(keys, 'r1') and hasattr(keys, 'g')     # arm M+G: both sets; which = all | r1 | g (owner 15.10)
    group = ((lambda k: name_segmentation(tok, tok.encode(' ' + s.people[k].name))) if engram or combined
             else (lambda k: len(s.people[k].name.split())))
    by_len = {}
    for j in pool:
        by_len.setdefault(group(j), []).append(j)
    follow = tok.encode(' was')
    pairs, maps = {}, {}
    no_partner = 0
    for i in people:
        cand = by_len[group(i)]
        if len(cand) < 2:                              # no Y with the same grouping (step 4: n_no_partner) -- X left out
            no_partner += 1
            continue
        while True:
            j = cand[int(rng.integers(len(cand)))]
            if j != i:
                break
        if combined:
            sx, sy = {}, {}
            for p_, d_ in ((s.people[i], sx), (s.people[j], sy)):
                ids = tok.encode(' ' + p_.name)
                if which in ('all', 'r1'):
                    d_.update({('r1',) + k_: v_ for k_, v_ in name_slots(keys.r1, tok, ids, follow).items()})
                if which in ('all', 'g'):
                    d_.update({('g',) + k_: v_ for k_, v_ in engram_slots(keys.g, tok, ids).items()})
        elif engram:
            sx = engram_slots(keys, tok, tok.encode(' ' + s.people[i].name))
            sy = engram_slots(keys, tok, tok.encode(' ' + s.people[j].name))
        else:
            sx = name_slots(keys, tok, tok.encode(' ' + s.people[i].name), follow)
            sy = name_slots(keys, tok, tok.encode(' ' + s.people[j].name), follow)
        common = [k for k in sorted(sx) if k in sy]
        pairs[i] = j
        maps[i] = ({sx[k]: sy[k] for k in common}, len(sx))
    people = [i for i in people if i in pairs]
    world = {a: {p.values[a] for p in s.people} for a in ATTRS}
    out = {}
    for a in ATTRS:
        c = dict.fromkeys(('row', 'text', 'other', 'invalid', 'same'), 0)
        groups = {}
        for i in people:
            groups.setdefault(len(probe_bio(tok, s.people[i], i, a)), []).append(i)
        n_new = max(len(tok.encode(' ' + v + '.')) for v in world[a]) + 1
        for _, idx in sorted(groups.items()):
            for b in range(0, len(idx), batch_size):
                ch = idx[b:b + batch_size]
                x = torch.tensor([probe_bio(tok, s.people[i], i, a) for i in ch], dtype=torch.long)
                w = x.shape[1]
                for _ in range(n_new):
                    ev_row, ev_pos, ev_end = keys.events(x)
                    for r, i in enumerate(ch):                          # X's rows -> Y's rows, per batch row
                        m = maps[i][0]
                        if m:
                            src = torch.tensor(list(m.keys()))
                            dst = torch.tensor(list(m.values()))
                            row = ev_row[r]
                            hit = row[:, None] == src[None, :]
                            ev_row[r] = torch.where(hit.any(1), dst[hit.to(torch.uint8).argmax(1)], row)
                    u, loc = localize(ev_row)
                    model.memory.ext = (loc.to(device), ev_pos.to(device), rows_fn(u),
                                        None if ev_end is None else ev_end.to(device))
                    try:
                        logits, _ = model(x.to(device))
                    finally:
                        model.memory.ext = None
                    x = torch.cat([x, logits[:, -1].argmax(-1).cpu()[:, None]], 1)
                for i, row in zip(ch, x[:, w:].tolist()):
                    text = tok.decode(row).split('<|endoftext|>')[0].split('.')[0].strip()
                    vx, vy = s.people[i].values[a], s.people[pairs[i]].values[a]
                    if vx == vy:
                        c['same'] += 1
                        continue
                    k = classify(text, vx, vy, world[a])
                    c['row' if k == 'addr' else k] += 1
                    if records is not None:
                        records.append((a, i, pairs[i], text, 'row' if k == 'addr' else k))
        n = sum(c[k] for k in ('row', 'text', 'other', 'invalid'))
        out[a] = {k: c[k] / max(1, n) for k in ('row', 'text', 'other', 'invalid')} | {'n': n, 'same': c['same']}
    tot = {k: float(np.mean([out[a][k] for a in ATTRS])) for k in ('row', 'text', 'other', 'invalid')}
    return {'all': tot, 'by_attr': out, 'name_rows_per_person': float(np.mean([v[1] for v in maps.values()])),
            'swapped_per_person': float(np.mean([len(v[0]) for v in maps.values()])), 'no_partner': no_partner}
