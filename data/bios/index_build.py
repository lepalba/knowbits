"""
Step 4 (the INDEX notes (not in this repository) section 1.1): the index of a bioS stand -- df of every token n-gram (1..3) over the
documents of the TRAINING STREAM, the admission of keys, and the table of key classes by the generator.

The documents are exactly those a run trains on: epochs 0..E-1 of `BiosData.epoch_tokens` with the
stream's rng (seed, key + epoch) -- every biography realisation (one per person per epoch, templates and
order drawn) and the slice of the question pool of that epoch. A realisation is a document; df counts
documents, not occurrences. Epochs are counted whole (the last one is cut by max_iters in training).

Classes come from the generator and are for the record only -- the model never sees them:
    name_full                   the n-gram is a person's whole name (names of <= 3 tokens)
    name_first / _middle / _last inside one word of a name
    name_cross                  inside a name, across a word boundary, not the whole name
    value_<group>               inside an attribute value: date, city, university, major, employer
    template                    inside a fixed piece of a biography or a question (with its periods)
    mixed                       none of these: the n-gram crosses a boundary between them
A key in several classes takes the first in this order and is counted as ambiguous.

    python data/bios/index_build.py $KNOWBITS_DATA_ROOT/bios/N80000_s1 --seed 1 --epochs 3608 --workers 12

Writes <stand>/index_s<seed>.npz (all counted keys, df, the admission mask, the class of every key) and
<stand>/index_s<seed>.json (the table by class, sizes, candidates per position on training rows).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from data.bios.compose import QTYPES, question_text                  # noqa: E402
from data.bios.generate import ATTRS                                  # noqa: E402
from data.bios.loader import FIXED, BiosData                          # noqa: E402
from textindex import unpack  # noqa: E402
from textindex import (NMAX, Index, admit, count_codes, doc_unique_codes,  # noqa: E402
                       form_classes, form_homogeneous, merge_counts, pack, token_form_classes)

CLASSES = ('name_full', 'name_first', 'name_middle', 'name_last', 'name_cross',
           'value_date', 'value_city', 'value_university', 'value_major', 'value_employer',
           'template', 'mixed')
VALUE_GROUP = {'birth_date': 'value_date', 'birth_city': 'value_city', 'work_city': 'value_city',
               'university': 'value_university', 'major': 'value_major', 'employer': 'value_employer'}

_DATA = None


def _count_epochs(args):
    seed, key, epochs = args
    d = _DATA
    parts, n_docs = [], 0
    for e in epochs:
        toks = d.epoch_tokens(np.random.default_rng([seed, key + e]), e)
        n_docs += int((toks == d.eot).sum())
        parts.append(count_codes(doc_unique_codes(toks, d.eot, d.vocab_size)))
        if len(parts) >= 8:
            parts = [merge_counts(parts)]
    return merge_counts(parts), n_docs


def count_df(data, seed, epochs, key=1000, workers=1, log=print):
    """ (codes, df, n_docs) over epochs 0..epochs-1 of the training stream """
    global _DATA
    _DATA = data
    chunk = 8
    jobs = [(seed, key, list(range(s, min(s + chunk, epochs)))) for s in range(0, epochs, chunk)]
    parts, n_docs, t0 = [], 0, time.time()
    if workers > 1:
        with mp.get_context('fork').Pool(workers) as pool:
            for k, (cnt, nd) in enumerate(pool.imap_unordered(_count_epochs, jobs)):
                parts.append(cnt)
                n_docs += nd
                if len(parts) >= 16:
                    parts = [merge_counts(parts)]
                if (k + 1) % max(1, len(jobs) // 20) == 0:
                    log(f"  df: {min((k + 1) * chunk, epochs)}/{epochs} эпох, {time.time() - t0:.0f} с")
    else:
        for job in jobs:
            cnt, nd = _count_epochs(job)
            parts.append(cnt)
            n_docs += nd
    codes, df = merge_counts(parts)
    return codes, df, n_docs


# ------------------------------------------------------------------------ classes by the generator

def _ngrams(seq, nmax=NMAX):
    seq = [int(t) for t in seq]
    for i in range(len(seq)):
        for n in range(1, nmax + 1):
            if i + n <= len(seq):
                yield i, n, tuple(seq[i:i + n])


def _word_index(tok, ids):
    """ word number of every token of ' first middle last' (a token with a leading space opens a word) """
    w, out = -1, []
    for t in ids:
        if tok.vocab[int(t)].startswith(' '):
            w += 1
        out.append(max(w, 0))
    return out


def _find(seq, sub):
    n = len(sub)
    return [i for i in range(len(seq) - n + 1) if seq[i:i + n] == sub]


def class_sets(data, n_questions=3000, seed=0):
    """ class -> set of codes (every n-gram the generator can put in that class) """
    V, tok = data.vocab_size, data.tok
    sets = {c: set() for c in CLASSES if c != 'mixed'}
    roles = ('name_first', 'name_middle', 'name_last')
    for ids in data.name_ids:
        ids = ids.tolist()
        wi = _word_index(tok, ids)
        for i, n, ng in _ngrams(ids):
            if n == len(ids):
                sets['name_full'].add(pack(ng, V))
            elif wi[i] == wi[i + n - 1]:
                sets[roles[min(wi[i], 2)]].add(pack(ng, V))
            else:
                sets['name_cross'].add(pack(ng, V))
    # values: the value without the period the loader glues on (the period is template punctuation),
    # unless BPE merged it into the last token -- then the merged sequence is the value
    period = tok.encode_chunk('.')
    for p, vals in zip(data.people, data.value_ids):
        for a in ATTRS:
            core = tok.encode_chunk(' ' + p.values[a])
            full = vals[a].tolist()
            seq = core if full == list(core) + list(period) else full
            for _, _, ng in _ngrams(seq):
                sets[VALUE_GROUP[a]].add(pack(ng, V))
    # template: the fixed pieces of the biography skeletons, alone and after the period that ends the
    # previous sentence (and the lone period at the end of a biography)
    runs = [list(period)]
    for items in data.skeletons.values():
        for k, (kind, ids) in enumerate(items):
            if kind == FIXED:
                runs.append(ids.tolist())
                if k == 0:
                    runs.append(list(period) + ids.tolist())
    # questions: rendered on random pairs, names and values cut out by matching, the rest is template
    rng = np.random.default_rng(seed)
    people = data.people
    for _ in range(n_questions):
        i, j = (int(v) for v in rng.choice(len(people), size=2, replace=False))
        qt = QTYPES[int(rng.integers(len(QTYPES)))]
        q, ans = question_text(qt, people[i], people[j])
        seq = list(tok.encode_chunk(q + ans))
        cut = np.zeros(len(seq), dtype=bool)
        spans = [data.name_ids[i].tolist(), data.name_ids[j].tolist()]
        for pp in (people[i], people[j]):
            spans.append(list(tok.encode_chunk(' ' + pp.values['work_city'])))
            spans.append(list(tok.encode_chunk(' ' + pp.values['birth_city'])))
            spans.append(list(tok.encode_chunk(' ' + pp.values['birth_date'].rsplit(' ', 1)[1])))
        for sp in spans:
            for s in _find(seq, sp):
                cut[s:s + len(sp)] = True
        run = []
        for t, c in zip(seq, cut):
            if c:
                if run:
                    runs.append(run)
                run = []
            else:
                run.append(t)
        if run:
            runs.append(run)
    for run in runs:
        for _, _, ng in _ngrams(run):
            sets['template'].add(pack(ng, V))
    return sets


def classify(codes, sets):
    """ class index per code (into CLASSES) and an ambiguity flag """
    cls = np.full(len(codes), CLASSES.index('mixed'), dtype=np.int8)
    n_in = np.zeros(len(codes), dtype=np.int8)
    for k in reversed(range(len(CLASSES) - 1)):        # the first class in the order wins
        s = np.fromiter(sets[CLASSES[k]], dtype=np.int64)
        member = np.isin(codes, s)
        cls[member] = k
        n_in += member
    return cls, n_in > 1


def table(codes, df, ok, cls, amb, n_docs, k_min, df_max):
    rows = {}
    for k, name in enumerate(CLASSES):
        sel = cls == k
        d, a = df[sel], ok[sel]
        frac = d[a] / n_docs
        rows[name] = {
            'keys': int(sel.sum()), 'admitted': int(a.sum()),
            'below_k_min': int((d < k_min).sum()), 'above_df_max': int((d > df_max * n_docs).sum()),
            'ambiguous': int(amb[sel].sum()),
            'df_frac_admitted': None if not a.any() else
            {'min': float(frac.min()), 'median': float(np.median(frac)), 'max': float(frac.max())},
            'df_frac_all': None if not sel.any() else
            {'min': float(d.min() / n_docs), 'median': float(np.median(d) / n_docs),
             'max': float(d.max() / n_docs)},
        }
    return rows


def candidate_stats(data, index, seed, n_rows=256, key=1000):
    """ candidates per position on the first rows of epoch 0 of the stream (what a batch sees) """
    import torch
    from textindex import candidates_torch
    toks = data.epoch_tokens(np.random.default_rng([seed, key]), 0)
    b = data.block_size
    n = min(n_rows, (len(toks) - 1) // b)
    x = torch.tensor(np.stack([toks[i * b:(i + 1) * b] for i in range(n)]).astype(np.int64))
    codes = torch.tensor(index.codes)
    counts = []
    for s in range(0, n, 16):
        _, mask = candidates_torch(x[s:s + 16], codes, data.eot, data.vocab_size)
        counts.append(mask.sum(-1).flatten())
    c = torch.cat(counts).double()
    pos = c[c > 0]
    return {'rows': n, 'mean_all': float(c.mean()), 'mean_read': float(pos.mean()), 'p90_all': float(c.quantile(0.9)),
            'max': int(c.max()), 'p50_read': float(pos.median()),
            'p90_read': float(pos.quantile(0.9)), 'share_read': float((c > 0).double().mean())}


def long_names_identified(data, index_codes):
    """ people whose name is longer than three tokens (no single full-name key): how many have an ADMITTED n-gram inside
    the name that spans words and belongs to no one else """
    V = data.vocab_size
    owner = {}
    per = []
    for i, ids in enumerate(data.name_ids):
        ids = ids.tolist()
        wi = _word_index(data.tok, ids)
        cs = {pack(ids[s:s + n], V) for s in range(len(ids)) for n in range(2, NMAX + 1)
              if s + n <= len(ids) and wi[s] != wi[s + n - 1]}
        for c in cs:
            owner[c] = owner.get(c, 0) + 1
        per.append((len(ids) > NMAX, cs))
    adm = set(np.asarray(index_codes).tolist())
    long = [cs for is_long, cs in per if is_long]
    ok = sum(any(c in adm and owner[c] == 1 for c in cs) for cs in long)
    return {'long_names': len(long), 'identified': ok}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('stand')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--epochs', type=int, required=True)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--k-min', type=int, default=2)
    ap.add_argument('--df-max', type=float, default=0.02)
    ap.add_argument('--counts', default=None, help='reuse the df of an earlier run (npz) -- re-admission only')
    ap.add_argument('--form', action='store_true',
                    help='second criterion (owner, 08.10): multi-token keys only if all tokens are of one form class')
    ap.add_argument('--form-stats', default=None,
                    help='refined rule (owner, 08.10 evening): classes by token type from data/bios/form_stats.py')
    a = ap.parse_args(argv)
    t0 = time.time()
    data = BiosData(a.stand)
    log = lambda s: print(f"[{time.time() - t0:7.0f} с] {s}", flush=True)
    stem = os.path.join(a.stand, f'index_s{a.seed}')
    if a.counts:
        z = np.load(a.counts)
        codes, df, n_docs = z['codes'], z['df'], int(z['n_docs'])
        log(f"df из {a.counts}: {len(codes):,} ключей, {n_docs:,} документов")
    else:
        codes, df, n_docs = count_df(data, a.seed, a.epochs, workers=a.workers, log=log)
        np.savez(stem + '_df.npz', codes=codes, df=df, n_docs=n_docs, epochs=a.epochs, seed=a.seed)
        log(f"df: {len(codes):,} различных ключей, {n_docs:,} документов")
    ok = admit(codes, df, n_docs, a.k_min, a.df_max)
    form = None
    if a.form:
        if a.form_stats:
            z = np.load(a.form_stats)
            tcls, form = form_classes(data.tok.vocab, z['tot'], z['start'], z['pair_codes'], z['pair_counts'])
            sets0 = class_sets(data, n_questions=0)
            name_tok = {t for c in ('name_full', 'name_first', 'name_middle', 'name_last', 'name_cross')
                        for code in sets0[c] for t in unpack(code, data.vocab_size)}
            name_tok = np.array(sorted(name_tok))
            form['name_tokens'] = int(len(name_tok))
            form['name_tokens_entity'] = int((tcls[name_tok] == 0).sum())
            form['name_tokens_lower'] = [data.tok.vocab[t] for t in name_tok[tcls[name_tok] != 0]][:50]
            form['pieces'] = {s_: int(tcls[data.tok.vocab.index(s_)]) for s_ in ('o', 're')
                              if s_ in data.tok.vocab}
        else:
            stream = data.epoch_tokens(np.random.default_rng([a.seed, 1000]), 0)
            tcls, form = token_form_classes(data.tok.vocab, stream)
        ok_freq = ok.copy()
        ok &= form_homogeneous(codes, tcls, data.vocab_size)
        form['rejected_by_form'] = int((ok_freq & ~ok).sum())
        log(f"форма: {form}")
    sets = class_sets(data)
    cls, amb = classify(codes, sets)
    tab = table(codes, df, ok, cls, amb, n_docs, a.k_min, a.df_max)
    tag = f'_dfmax{a.df_max:g}' if a.df_max != 0.02 else ''
    index = Index(codes[ok], df[ok], data.vocab_size, data.eot, n_docs, a.k_min, a.df_max)
    index.save(stem + tag + '.npz', row_class=cls[ok], epochs=a.epochs, seed=a.seed, form=bool(a.form))
    cand = candidate_stats(data, index, a.seed)
    longn = long_names_identified(data, index.codes)
    dv = 64
    sizes = {'V_MB_bf16': len(index) * dv * 2 / 2**20, 'K_MB_bf16': len(index) * dv * 2 / 2**20,
             'V_params': len(index) * dv}
    meta = {'stand': os.path.basename(os.path.normpath(a.stand)), 'seed': a.seed, 'epochs': a.epochs,
            'n_docs': n_docs, 'k_min': a.k_min, 'df_max': a.df_max, 'keys_counted': int(len(codes)),
            'rows': int(ok.sum()), 'classes': tab, 'candidates': cand, 'form': form,
            'long_names': longn, 'sizes_dv64': sizes,
            'class_order': list(CLASSES), 'seconds': round(time.time() - t0, 1)}
    with open(stem + tag + '.json', 'w') as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    print(f"документов {n_docs:,}; ключей {len(codes):,}; допущено {int(ok.sum()):,} "
          f"(k_min {a.k_min}, df_max {a.df_max:g} = {a.df_max * n_docs:,.0f} док.)")
    print(f"{'класс':<18}{'ключей':>11}{'допущено':>11}{'< k_min':>10}{'> df_max':>10}{'неодн.':>8}"
          f"   df/док. допущенных (min / медиана / max)")
    for name, r in tab.items():
        f = r['df_frac_admitted']
        rng_s = '—' if f is None else f"{f['min']:.2e} / {f['median']:.2e} / {f['max']:.2e}"
        print(f"{name:<18}{r['keys']:>11,}{r['admitted']:>11,}{r['below_k_min']:>10,}"
              f"{r['above_df_max']:>10,}{r['ambiguous']:>8,}   {rng_s}")
    print(f"кандидатов на позицию (обучающие строки эпохи 0, {cand['rows']}): среднее {cand['mean_all']:.1f}, "
          f"среди читающих {cand['mean_read']:.1f} (медиана {cand['p50_read']:.0f}, p90 {cand['p90_read']:.0f}), "
          f"максимум {cand['max']}; читают {100 * cand['share_read']:.1f} % позиций; p90 по всем {cand['p90_all']:.0f}")
    print(f"имена длиннее трёх токенов: {longn['identified']:,} из {longn['long_names']:,} идентифицируются своей межсловной "
          f"n-граммой; V {sizes['V_MB_bf16']:.1f} МБ bf16 (K столько же), {sizes['V_params']:,} параметров")
    return 0


if __name__ == '__main__':
    sys.exit(main())
