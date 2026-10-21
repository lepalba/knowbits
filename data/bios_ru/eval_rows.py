"""
Step 6 (the BIOS_RU notes (not in this repository) sections 3-4; owner, the project log, 11.10 08:29): on a bioS-RU checkpoint --

(1) the ROW SWAP by language (section 4, «подмена строки по языкам»), the step-4 test (eval/swap_index_row.py) under the key rule r1:
    X -- bio-only people of a class (2000, the recall subsample, seed 7), Y -- a random bio-only person != X with the same number of
    name words (seed 1). X's rows are the rows of the admitted word n-grams of X's name (r1: n-grams of words, the KEYS notes (not in this repository)), found by
    the memory's own stage 1 on the n-gram text: the rows of an n-gram = its candidates minus those of its proper sub-n-grams. One
    set of rows serves both languages -- the Russian forms of every case are aliases of the English rows (the BIOS_RU notes (not in this repository) 1.5). During the
    read every row of X's set is replaced by Y's row of the same (offset, n) (IndexMemory.remap). Two variants: the FULL-NAME rows
    (n-grams over more than one word, as step 4) and ALL rows of the name (+ single words; diagnostic (a) of 10.10). The probe
    biography of section 3.1 (plan seed (1, X)) in the class's language (EN in English, RU in Russian, BI in both), cut at the read
    point of each attribute, greedy continuation: `row` (Y's value), `text` (X's), `other`, `invalid`; equal values apart.
    «Бит через память» = bits/person (BitsEvaluator on the class's language view, the same 2000) x share `row` / d_v; and, for the
    record, sum_a bits_a x share_a / d_v.

(2) FLEXION on biographical frames (section 3.2, the replacement of 11.10 -- the training is unchanged): RU bio-only people; for each
    attribute a and each frame holding the name in an oblique case (frames 7..9, prefix 0 -- the frames of training), the prompt is
    EOT + that sentence cut at the value, greedy continuation; recall = share of values continued exactly. Keys of the oblique forms:
    the ORACLE (the stand's alias table, every case aliased) against R2 (the Snowball stem chosen before the run: an oblique name
    word whose stem equals the stem of its nominative is read as the nominative word, otherwise it has no key -- the same rule as
    eval_keys.flexion). The nominative frame 0 (opening, prefix 0) with the same people -- reference, record.

    python data/bios_ru/eval_rows.py out/s6_RU25_N80k_s1 --data $D/bios/N80000_s1_ru25 [--persons 2000]

Written atomically to eval_rows.json (one key per checkpoint) in the run directory.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import wordkeys as wk                                                   # noqa: E402
from data.bios.generate import ATTRS, N_FRAMES                          # noqa: E402
from data.bios.loader import NAME, VALUE                                # noqa: E402
from data.bios_ru import lang                                           # noqa: E402
from data.bios_ru.eval_keys import KeyFunction                          # noqa: E402
from data.bios_ru.stand import BI, CLASS_NAMES, EN, RU, BiosRuData, question      # noqa: E402
from eval import latent_probe as lp                                     # noqa: E402
from eval.accum_check import load_model                                 # noqa: E402
from eval.by_passes import write_atomic                                 # noqa: E402
from eval.knowbits import BitsEvaluator                                 # noqa: E402
from data.bios.index_build import _word_index                           # noqa: E402
from eval.swap_index_row import Q_ATTR, _new, _qvalue, _tally, greedy_swapped, shares    # noqa: E402
from textindex import NMAX                                              # noqa: E402

OBLIQUE_FRAMES = (7, 8, 9)


def bio(d, i, plan, language):
    """ -> (ids with a leading EOT, {attr: read point}) in the given language; oblique name slots in their case """
    p = d.people[i]
    sk = d.skeletons if language == EN else d.skeletons_ru
    vals = d.value_ids[i] if language == EN else d.value_ids_ru[i]
    ids, read = [d.eot], {}
    for k, (attr, tidx) in enumerate(plan):
        for kind, x in sk[(attr, tidx, k == 0, p.gender)]:
            if kind == NAME:
                piece = d.name_ids[i] if language == EN else d.name_ids_ru[x][i]
            elif kind == VALUE:
                read[attr] = len(ids) - 1
                piece = vals[attr]
            else:
                piece = x
            ids.extend(int(t) for t in piece)
    return ids, read


def sentence(d, i, attr, tidx, opening):
    """ EOT + one Russian sentence cut before the value """
    p = d.people[i]
    ids = [d.eot]
    for kind, x in d.skeletons_ru[(attr, tidx, opening, p.gender)]:
        if kind == VALUE:
            return ids
        ids.extend(int(t) for t in (d.name_ids_ru[x][i] if kind == NAME else x))
    raise AssertionError('no value slot')


class NameRows:
    """ rows of the name's key slots, read off the memory's own stage 1 on EOT + name + a following word: every event (activation
    position t, length n) with an admitted key is a slot. Rule r1 (word n-grams): a key activates on the first token AFTER its last
    word -- the following word is needed, a period would end the n-gram without activating it (the defect of 11.10, fixed here);
    the slot is (first word, n words). Rule r0 (token n-grams, step 4): a key is active on its last token; the slot is (first
    token, n tokens). Full-name slots: r1 -- n >= 2 words; r0 -- n-grams spanning more than one word (step 4). """

    def __init__(self, model, d):
        self.mem, self.tok, self.eot = model.memory, d.tok, d.eot
        self.r1 = getattr(self.mem, 'key_rule', 'r0') == 'r1'
        self.follow = list(d.tok.encode(' was'))[:1]

    def slots(self, name_ids, all_rows):
        ids = [int(t) for t in name_ids]
        L = len(ids)
        wi = _word_index(self.tok, ids)
        x = torch.tensor([[self.eot] + ids + self.follow], device=self.mem.codes.device)
        rows, _ = self.mem.candidates(x)
        nmax = self.mem.nmax
        out = {}
        for e, r in enumerate(rows[0].tolist()):
            if r < 0:
                continue
            t, n = divmod(e, nmax)
            n += 1
            if self.r1:
                if not 2 <= t <= L + 1:
                    continue
                end = wi[t - 2]
                if t <= L and wi[t - 1] == end:          # activation inside a word: not a word end
                    continue
                slot = (end - n + 1, n)
                if n < 2 and not all_rows:
                    continue
            else:
                if not (1 <= t <= L and t - n >= 0):
                    continue
                slot = (t - n, n)
                if wi[t - n] == wi[t - 1] and not all_rows:
                    continue
            out[slot] = r
        return out


def segmentation(d, i):
    wi = _word_index(d.tok, d.name_ids[i])
    return tuple(wi.count(w) for w in range(max(wi) + 1))


def partners(d, xs, pool, seed=1, r1=True):
    """ X -> Y: a random bio-only person != X with the same number of name words (r1) / tokens per word (r0, step 4) """
    rng = np.random.default_rng(seed)
    key = (lambda j: len(d.people[j].name.split())) if r1 else (lambda j: segmentation(d, j))
    by = {}
    for j in pool:
        by.setdefault(key(j), []).append(j)
    out = {}
    for i in xs:
        cand = by.get(key(i), [])
        if len(cand) < 2:
            continue
        while True:
            j = cand[int(rng.integers(len(cand)))]
            if j != i:
                out[i] = j
                break
    return out


def run_swap(model, d, xs, pairs, maps, language, device, batch_size):
    vals = (lambda k, a: d.people[k].values[a]) if language == EN else (lambda k, a: lang.value_ru(d.people[k], a))
    world = {a: {vals(k, a) for k in range(len(d.people))} for a in ATTRS}
    max_len = {a: max(len(d.tok.encode(' ' + v + '.')) for v in world[a]) for a in ATTRS}
    out = {}
    for a in ATTRS:
        c, by_len = _new(), {}
        for i in xs:
            ids, read = bio(d, i, lp.plan_of(i, 1), language)
            by_len.setdefault(read[a] + 1, []).append((i, ids[:read[a] + 1]))
        for _, group in sorted(by_len.items()):
            for s in range(0, len(group), batch_size):
                chunk = group[s:s + batch_size]
                gen = greedy_swapped(model, [p for _, p in chunk], [maps[i] for i, _ in chunk], max_len[a] + 1, device)
                for (i, _), g in zip(chunk, gen):
                    text = d.tok.decode(g).split('.')[0].strip()
                    _tally(c, text, vals(i, a), vals(pairs[i], a), world[a])
        out[a] = c
    return out


def recall_frames(model, d, xs, frames, device, batch_size):
    """ {attr: {frame: share exact}} for one-sentence prompts in Russian """
    out = {}
    for a in ATTRS:
        out[a] = {}
        for f in frames:
            by_len = {}
            for i in xs:
                p = sentence(d, i, a, f, opening=(f == 0))
                by_len.setdefault(len(p), []).append((i, p))
            n_new = max(len(d.value_ids_ru[i][a]) for i in xs) + 1
            hit = 0
            for _, group in sorted(by_len.items()):
                for s in range(0, len(group), batch_size):
                    chunk = group[s:s + batch_size]
                    gen = greedy_swapped(model, [p for _, p in chunk], [([], [])] * len(chunk), n_new, device)
                    for (i, _), g in zip(chunk, gen):
                        hit += d.tok.decode(g).split('.')[0].strip() == lang.value_ru(d.people[i], a)
            out[a][f] = hit / len(xs)
    return out


def r2_entries(d, kf, lex):
    """ eval_keys.flexion's R2 cache, verbatim: oblique form -> nominative word id if the Snowball stems agree, else -1 """
    import snowballstemmer
    st = snowballstemmer.stemmer('russian')
    sid = {s: i for i, s in enumerate(lex.strings)}
    entries, seen, n_forms, n_hit = {}, set(), 0, 0
    for p in d.people:
        for word, g in lang.name_words(p):
            for case in ('gen', 'dat'):
                f = lang.decline(word, g, case)
                if f == word or (f, word) in seen:
                    continue
                seen.add((f, word))
                n_forms += 1
                hit = st.stemWord(f.lower()) == st.stemWord(word.lower())
                n_hit += hit
                entries[kf.tuple_hash(f)] = sid[wk.normalize(word)] if hit else -1
    return entries, 1 - n_hit / max(1, n_forms)


def run_questions(model, d, xs, pairs, maps, pool, language, device, batch_size, ru, seed=2):
    """ step 4's question form: X first with a random bio-only partner Z (seed 2), cut after "<X's name>:" -- the next value is
    X's year / work city / birth city; in the given language (the stand's question renderers) """
    from data.bios.compose import QTYPES, question_text
    rng = np.random.default_rng(seed)
    P = d.people
    name = (lambda k: P[k].name) if language == EN else (lambda k: lang.name_ru(P[k], 'nom'))
    qval = ((lambda k, at: _qvalue(P[k], at)) if language == EN else
            (lambda k, at: _qvalue(P[k], at) if at == 'year' else lang.value_ru(P[k], at)))
    out = {}
    for qt in QTYPES:
        attr = Q_ATTR[qt]
        values = {qval(k, attr) for k in range(len(P))}
        c, by_len = _new(), {}
        for i in xs:
            while True:
                z = pool[int(rng.integers(len(pool)))]
                if z not in (i, pairs[i]):
                    break
            q = (question(P, i, z, qt, language) if ru else question_text(qt, P[i], P[z]))[0]
            ids = [d.eot] + list(d.tok.encode(q + f' {name(i)}:'))
            by_len.setdefault(len(ids), []).append((i, ids))
        n_new = max(len(d.tok.encode(' ' + v + '.')) for v in values) + 1
        for _, group in sorted(by_len.items()):
            for s0 in range(0, len(group), batch_size):
                chunk = group[s0:s0 + batch_size]
                gen = greedy_swapped(model, [p for _, p in chunk], [maps[i] for i, _ in chunk], n_new, device)
                for (i, _), g in zip(chunk, gen):
                    text = d.tok.decode(g).split('.')[0].strip()
                    _tally(c, text, qval(i, attr), qval(pairs[i], attr), values)
        out[qt] = c
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--data', required=True)
    ap.add_argument('--ckpt', default='ckpt.pt')
    ap.add_argument('--index', default='index_r1_s1')
    ap.add_argument('--persons', type=int, default=2000)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--seed', type=int, default=1, help='choice of Y')
    ap.add_argument('--no-swap', action='store_true')
    ap.add_argument('--no-flexion', action='store_true')
    ap.add_argument('--out-name', default='eval_rows.json')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args(argv)
    t0 = time.time()
    model, ck = load_model(os.path.join(a.run_dir, a.ckpt), a.device)
    ru = os.path.exists(os.path.join(a.data, 'bios_ru.json'))
    if ru:
        d = BiosRuData(a.data)
    else:                                            # a step-4 stand (validation of the swap on I-sum, rule r0)
        from data.bios.loader import BiosData
        d = BiosData(a.data, block_size=model.config.block_size)
    dv = model.memory.dv
    res = {'ckpt': a.ckpt, 'at_iter': ck.get('iter_num'), 'y_seed': a.seed, 'd_v': dv, 'stand': 'bios_ru' if ru else 'bios',
           'key_rule': getattr(model.memory, 'key_rule', 'r0'), 'swap': {}}
    pool = [int(i) for i in np.load(os.path.join(a.data, 'bio_only.npy')).tolist()]
    nr = NameRows(model, d)
    classes = ([(c, [i for i in pool if int(d.lang[i]) == c]) for c in (EN, RU, BI)] if ru else [(EN, pool)])
    with torch.no_grad():
        for c, people in ([] if a.no_swap else classes):
            if not people:
                continue
            cname = CLASS_NAMES[c] if ru else 'ALL'
            bio_langs = ((EN, RU) if c == BI else (c,)) if ru else (EN,)
            q_langs = (EN, RU) if ru else (EN,)
            ev = BitsEvaluator(d if bio_langs[0] == EN else d.view(RU), device=a.device, population=people, subsample=a.persons)
            pairs = partners(d, list(ev.subsample), pool, a.seed, r1=nr.r1)
            xs = sorted(pairs)
            bits_cache = {}
            for all_rows in (False, True):
                maps, dropped, n_rows = {}, 0, 0
                for i in xs:
                    sx, sy = nr.slots(d.name_ids[i], all_rows), nr.slots(d.name_ids[pairs[i]], all_rows)
                    keep = [(sx[k], sy[k]) for k in sorted(sx) if k in sy]
                    dropped += len(sx) - len(keep)
                    maps[i] = ([u for u, _ in keep], [v for _, v in keep])
                    n_rows += len(keep)
                variant = 'all' if all_rows else 'full'
                for language in bio_langs:
                    view = d if language == EN else d.view(RU)
                    if language not in bits_cache:
                        bits_cache[language] = BitsEvaluator(view, device=a.device, population=people,
                                                             subsample=a.persons).evaluate(model, indices=xs)
                    bits = bits_cache[language]
                    cs = run_swap(model, d, xs, pairs, maps, language, a.device, a.batch_size)
                    tot = {k: sum(x[k] for x in cs.values()) for k in _new()}
                    sh = shares(tot)
                    by = {k: shares(x) | {'same': x['same']} for k, x in cs.items()}
                    bpp = bits['bits_per_person']
                    per_attr = {k: bits['bits_by_attr'][k] / bits['n_persons'] for k in ATTRS}
                    key = f"bio_{cname}_{'en' if language == EN else 'ru'}#{variant}"
                    res['swap'][key] = {
                        'n_persons': len(xs), 'rows_swapped_per_person': n_rows / max(1, len(xs)), 'slots_without_partner': dropped,
                        'all': sh, 'by_attr': by, 'bits_per_person': bpp, 'bits_by_attr': per_attr,
                        'bits_through_memory': bpp * sh['row'] / dv,
                        'bits_through_memory_by_attr': sum(per_attr[k] * by[k]['row'] for k in ATTRS) / dv}
                    print(f"   подмена {key:<16} строка {100 * sh['row']:5.1f}  текст {100 * sh['text']:5.1f}  иное "
                          f"{100 * sh['other']:5.1f}  невал. {100 * sh['invalid']:5.1f}; бит/чел {bpp:.2f}, через память "
                          f"{res['swap'][key]['bits_through_memory']:.3f}; строк на чел. {n_rows / max(1, len(xs)):.2f}", flush=True)
                for language in q_langs:
                    cs = run_questions(model, d, xs, pairs, maps, pool, language, a.device, a.batch_size, ru)
                    tot = {k: sum(x[k] for x in cs.values()) for k in _new()}
                    sh = shares(tot)
                    key = f"question_{cname}_{'en' if language == EN else 'ru'}#{variant}"
                    res['swap'][key] = {'n_persons': len(xs), 'all': sh,
                                        'by_type': {k: shares(x) | {'same': x['same']} for k, x in cs.items()}}
                    print(f"   подмена {key:<21} строка {100 * sh['row']:5.1f}  текст {100 * sh['text']:5.1f}  иное "
                          f"{100 * sh['other']:5.1f}  невал. {100 * sh['invalid']:5.1f}", flush=True)
        if ru and not a.no_flexion:
            ru_people = [i for i in pool if int(d.lang[i]) == RU]
            xs = list(BitsEvaluator(d.view(RU), device=a.device, population=ru_people, subsample=a.persons).subsample)
            lex = wk.Lexicon.load(os.path.join(a.data, a.index + '_lex.npz'))
            kf = KeyFunction(model, d.tok)
            frames = OBLIQUE_FRAMES + (0,)
            oracle = recall_frames(model, d, xs, frames, a.device, a.batch_size)
            entries, miss = r2_entries(d, kf, lex)
            kf.install(entries)
            try:
                r2 = recall_frames(model, d, xs, OBLIQUE_FRAMES, a.device, a.batch_size)
            finally:
                kf.restore()
            case_of = {(at, f): dict(d.skeletons_ru[(at, f, False, 0)])[NAME] for at in ATTRS for f in OBLIQUE_FRAMES}
            mean = lambda r, fs: float(np.mean([r[at][f] for at in ATTRS for f in fs]))
            res['flexion'] = {
                'n_persons': len(xs), 'stem_miss_share': miss, 'frames': list(OBLIQUE_FRAMES),
                'case_of_frame': {f'{k[0]}/{k[1]}': v for k, v in case_of.items()},
                'recall_oracle': mean(oracle, OBLIQUE_FRAMES), 'recall_r2': mean(r2, OBLIQUE_FRAMES),
                'recall_nominative_frame0': mean(oracle, (0,)),
                'by_attr_oracle': {at: float(np.mean([oracle[at][f] for f in OBLIQUE_FRAMES])) for at in ATTRS},
                'by_attr_r2': {at: float(np.mean([r2[at][f] for f in OBLIQUE_FRAMES])) for at in ATTRS},
                'by_case_oracle': {cs: float(np.mean([oracle[at][f] for (at, f), v in case_of.items() if v == cs])) for cs in ('gen', 'dat')},
                'by_case_r2': {cs: float(np.mean([r2[at][f] for (at, f), v in case_of.items() if v == cs])) for cs in ('gen', 'dat')},
                'raw_oracle': {at: {str(f): v for f, v in r.items()} for at, r in oracle.items()},
                'raw_r2': {at: {str(f): v for f, v in r.items()} for at, r in r2.items()}}
            fl = res['flexion']
            print(f"   флексия на фреймах (RU, косвенный падеж): recall оракул {100 * fl['recall_oracle']:.1f}, R2 "
                  f"{100 * fl['recall_r2']:.1f}; именительный (фрейм 0) {100 * fl['recall_nominative_frame0']:.1f}; промахов стема "
                  f"{100 * miss:.1f} %", flush=True)
    res['seconds'] = round(time.time() - t0, 1)
    out = os.path.join(a.run_dir, a.out_name)
    stored = json.load(open(out)) if os.path.exists(out) else {}
    stored[a.ckpt] = res
    write_atomic(out, stored)
    print(f"{os.path.basename(os.path.normpath(a.run_dir))} {a.ckpt}: eval_rows [{res['seconds']} с]")
    return 0


if __name__ == '__main__':
    sys.exit(main())
