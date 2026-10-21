"""
Step 6 (the BIOS_RU notes (not in this repository) section 3): evaluations of the KEY FUNCTION on a bioS-RU checkpoint -- minutes, no training.

3.1 typos   held-out bio-only pairs asked in the class's own language (EN people in English, RU in Russian), with ONE random
            edit (substitution, deletion, transposition of neighbours) in the surname of the first person, everywhere in the
            question. Keys three ways: R1 (the typo word has no key -- expected miss), R3 (the typo word, not in the dictionary
            of admitted words, is replaced by the nearest admitted word: Levenshtein <= 1 for length <= 6, <= 2 longer; several
            candidates -> the larger df; the KEYS notes (not in this repository) R3), the oracle alias (the typo word -> the true surname). κ of each, the
            clean κ of the same pairs, and the share of questions where the R3 correction is unique and right; κ of R3 on that
            subset (the expectation of section 6 is read there).
3.2 flexion (REPLACED 11.10 by data/bios_ru/eval_rows.py -- biographical frames with the oblique name; the questions below are
            outside the training distribution, the oracle itself reads -100; kept behind --old-flexion for the record)
            Russian questions with both names in the GENITIVE ('Чей год рождения раньше — Ивана Петрова или ...?', the answer
            unchanged), RU people. Keys: the oracle alias table (every case aliased) against R2 -- the Snowball stem (chosen
            before the run, the project log, 10.10 14:28): an oblique word whose stem equals the stem of its nominative is read as the
            nominative word, otherwise it has no key.
3.3 translit (record only, no verdict): not here -- the oracle aliases ARE the wrapper's transliteration on this stand.

Both R3 and R2 act in the key function only: the model's input tokens keep the typo / the case form; the word -> word id map of
the lexicon (buffers of the memory) gets cache entries (the KEYS notes (not in this repository): the correction cache lives in the alias table).

    python data/bios_ru/eval_keys.py out/s6_RU25_N80k_s1 --data $D/bios/N80000_s1_ru25 [--n 2000]

Written atomically to eval_keys.json in the run directory.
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

import wordkeys as wk                                                   # noqa: E402
from analysis.p3_gate import kappa                                      # noqa: E402
from data.bios_ru import lang                                                # noqa: E402
from data.bios_ru.stand import BiosRuData                                    # noqa: E402
from eval.accum_check import load_model                                # noqa: E402
from eval.by_passes import write_atomic                                # noqa: E402
from eval.compose import evaluate                                      # noqa: E402

LAT = 'abcdefghijklmnopqrstuvwxyz'
CYR = 'абвгдежзийклмнопрстуфхцчшщыэюя'


def levenshtein(a, b, cap=3):
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def typo(word, rng):
    """ one edit inside the word (not its first letter, which keeps the capital): substitution, deletion, transposition """
    alpha = CYR if any('а' <= ch <= 'я' or ch == 'ё' for ch in word.lower()) else LAT
    for _ in range(100):
        kind = int(rng.integers(3))
        k = int(rng.integers(1, len(word)))
        if kind == 0:
            ch = alpha[int(rng.integers(len(alpha)))]
            w = word[:k] + ch + word[k + 1:]
        elif kind == 1:
            w = word[:k] + word[k + 1:]
        else:
            if k + 1 >= len(word):
                continue
            w = word[:k] + word[k + 1] + word[k] + word[k + 2:]
        if w != word and len(w) >= 2:
            return w, ('sub', 'del', 'swap')[kind]
    raise ValueError(word)


class KeyFunction:
    """ the lexicon buffers of the memory with cache entries: token-tuple hash -> word id (-1: no key) """

    def __init__(self, model, tok):
        self.mem, self.tok = model.memory, tok
        self.base = (self.mem.wk_lex_hash.clone(), self.mem.wk_lex_id.clone())

    def tuple_hash(self, surface):
        ids = [self.tok.eot_id] + self.tok.encode(' ' + surface)
        w = wk.words(torch.tensor([ids]), self.mem.wk_kinds.cpu())
        return int(w['w_hash'][0, 0])

    def install(self, entries):
        """ entries: {tuple hash: word id}; replaces existing hashes """
        h, i = (t.cpu() for t in self.base)
        d = dict(zip(h.tolist(), i.tolist()))
        d.update(entries)
        ks = sorted(d)
        dev = self.mem.wk_lex_hash.device
        self.mem.wk_lex_hash = torch.tensor(ks, dtype=torch.long, device=dev)
        self.mem.wk_lex_id = torch.tensor([d[k] for k in ks], dtype=torch.long, device=dev)

    def restore(self):
        self.mem.wk_lex_hash, self.mem.wk_lex_id = self.base


def kap(model, rows, tok, device):
    if not rows:
        return None
    rep = evaluate(model, rows, tok, device, 32)
    return kappa(rep.get('choice_accuracy', rep['accuracy']))


def typos(model, d, kf, lex, adm_words, word_df, device, n, seed):
    sid = {s: i for i, s in enumerate(lex.strings)}
    by_len = {}
    for w in adm_words:
        by_len.setdefault(len(w), []).append(w)
    res = {}
    for c, l in (('EN', 'en'), ('RU', 'ru')):
        rows = [json.loads(x) for x in open(os.path.join(d.dir, f'eval_pairs_{c}_{l}.jsonl'))][:n]
        rng = np.random.default_rng([seed, 31, len(c)])
        bad, oracle, r3, uniq_ok, kinds = [], {}, {}, [], []
        for r in rows:
            p = d.people[r['i']]
            sur = p.last if l == 'en' else lang.name_words(p)[2][0]
            t, kind = typo(sur, rng)
            kinds.append(kind)
            q = r['q'].replace(sur, t)
            bad.append(dict(r, q=q))
            h = kf.tuple_hash(t)
            norm, true = wk.normalize(t), wk.normalize(sur)
            oracle[h] = sid[true]
            if norm in adm_words:                      # the typo is itself an admitted word: R3 never corrects it
                uniq_ok.append(norm == true)
                continue
            cap = 1 if len(norm) <= 6 else 2
            cands = [w for L in range(len(norm) - cap, len(norm) + cap + 1) for w in by_len.get(L, [])
                     if levenshtein(norm, w, cap) <= cap]
            if cands:
                best = max(cands, key=lambda w: (word_df.get(w, 0), w))
                r3[h] = sid[best]
                top = [w for w in cands if word_df.get(w, 0) == word_df.get(best, 0)]
                uniq_ok.append(len(top) == 1 and best == true)
            else:
                uniq_ok.append(False)
        uniq_ok = np.array(uniq_ok)
        out = {'n': len(rows), 'kinds': {k: kinds.count(k) for k in ('sub', 'del', 'swap')},
               'kappa_clean': kap(model, rows, d.tok, device), 'kappa_r1': kap(model, bad, d.tok, device),
               'r3_unique_right_share': float(uniq_ok.mean())}
        kf.install(r3)
        out['kappa_r3'] = kap(model, bad, d.tok, device)
        out['kappa_r3_on_unique_right'] = kap(model, [b for b, u in zip(bad, uniq_ok) if u], d.tok, device)
        out['kappa_clean_on_unique_right'] = kap(model, [b for b, u in zip(rows, uniq_ok) if u], d.tok, device)
        kf.restore()
        kf.install(oracle)
        out['kappa_oracle'] = kap(model, bad, d.tok, device)
        kf.restore()
        res[c] = out
    return res


GEN_Q = {'older': "Чей год рождения раньше — {A} или {B}?",
         'same_city': "Совпадает ли город работы {A} и {B}?",
         'same_birth': "Совпадает ли город рождения {A} и {B}?"}


def flexion(model, d, kf, lex, device, n):
    import snowballstemmer
    st = snowballstemmer.stemmer('russian')
    sid = {s: i for i, s in enumerate(lex.strings)}
    rows = [json.loads(x) for x in open(os.path.join(d.dir, 'eval_pairs_RU_ru.jsonl'))][:n]
    gen = []
    for r in rows:
        a, b = d.people[r['i']], d.people[r['j']]
        gen.append(dict(r, q=GEN_Q[r['type']].format(A=lang.name_ru(a, 'gen'), B=lang.name_ru(b, 'gen'))))
    # R2 over every oblique form of every name word of the stand
    entries, n_forms, n_hit = {}, 0, 0
    seen = set()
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
    out = {'n': len(gen), 'oblique_forms': n_forms, 'stem_miss_share': 1 - n_hit / max(1, n_forms),
           'kappa_nominative': kap(model, rows, d.tok, device), 'kappa_oracle': kap(model, gen, d.tok, device)}
    kf.install(entries)
    out['kappa_r2'] = kap(model, gen, d.tok, device)
    kf.restore()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--data', required=True)
    ap.add_argument('--ckpt', default='ckpt.pt')
    ap.add_argument('--index', default='index_r1_s1')
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--old-flexion', action='store_true', help='the replaced 3.2 (new question frames), record only')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args(argv)
    d = BiosRuData(a.data)
    model, ck = load_model(os.path.join(a.run_dir, a.ckpt), a.device)
    lex = wk.Lexicon.load(os.path.join(a.data, a.index + '_lex.npz'))
    z = np.load(os.path.join(a.data, a.index + '.npz'))
    W = len(lex)
    uni = [(int(c), int(f)) for c, f in zip(z['codes'], z['df']) if int(c) & 3 == 1]
    word_df = {lex.strings[c >> 2]: f for c, f in uni}
    adm_words = set(word_df)
    kf = KeyFunction(model, d.tok)
    with torch.no_grad():
        res = {'ckpt': a.ckpt, 'at_iter': ck.get('iter_num'), 'typos': typos(model, d, kf, lex, adm_words, word_df,
                                                                              a.device, a.n, a.seed),
               'flexion': flexion(model, d, kf, lex, a.device, a.n) if a.old_flexion else None}
    assert W == len(lex)
    out = os.path.join(a.run_dir, 'eval_keys.json')
    stored = json.load(open(out)) if os.path.exists(out) else {}
    stored[a.ckpt] = res
    write_atomic(out, stored)
    f = lambda x: '—' if x is None else f'{100 * x:.1f}'
    for c, t in res['typos'].items():
        print(f"опечатки {c}: κ чистый {f(t['kappa_clean'])}, R1 {f(t['kappa_r1'])}, R3 {f(t['kappa_r3'])}, оракул "
              f"{f(t['kappa_oracle'])}; R3 однозначно и верно {f(t['r3_unique_right_share'])} % (κ там {f(t['kappa_r3_on_unique_right'])}"
              f" при чистом {f(t['kappa_clean_on_unique_right'])})")
    fl = res['flexion']
    if fl is None:
        return 0
    print(f"флексия (RU, родительный): κ оракул {f(fl['kappa_oracle'])}, R2 {f(fl['kappa_r2'])}; промахов стема "
          f"{f(fl['stem_miss_share'])} %; κ в именительном {f(fl['kappa_nominative'])}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
