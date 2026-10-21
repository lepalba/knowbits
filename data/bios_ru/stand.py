"""
Step 6 (the BIOS_RU notes (not in this repository) 1.2-1.3): the bioS-RU stand over a bioS stand (the same world and people, seed 1; the generator is not
touched).

Languages: every person gets a class -- EN (English biographies only), RU (Russian only), BI (both; half of the realisations in
each language: the language of exposure e of person k is (e + k) mod 2) -- with shares (1 − f)/2, (1 − f)/2, f, assigned
independently inside the QA and the bio-only halves (stratified; seed `class_seed`). E ≈ 3600 exposures per person whatever f.

Training questions (QA people, three composition types of data/bios/compose.py, the stand's number per epoch): the language of a
question is drawn 50/50; its two people are drawn from the people who may appear in it -- EN or BI for an English question, RU
or BI for a Russian one. So an EN person never appears in a Russian question and an RU person never in an English one; cross-
language pressure comes only through BI people (spec 1.2 -- the stand's key property, tested on the rendered stream). Pairs are
drawn per epoch with the stand's conventions: half of same_city / same_birth from people sharing the city, no equal birth years
and no equal first name tokens for `older`, unordered pairs, never a held-out QA pair.

Evaluation sets (bio-only and QA, per class C in EN, RU, BI): the same pairs asked in English and in Russian --
eval_pairs_<C>_<l>.jsonl, eval_qa_<C>_<l>.jsonl, l in en, ru. κ-within = the class's own language, κ-cross = the other.

    python data/bios_ru/stand.py tokenizer $D/bios/N80000_s1                  # the joint BPE, once (1.3)
    python data/bios_ru/stand.py build $D/bios/N80000_s1 --f 0.25              # -> $D/bios/N80000_s1_ru25
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from data.bios_ru import lang                                                # noqa: E402
from data.bios_ru.tokenizer import RuBPETokenizer                            # noqa: E402
from data.bios import compose                                           # noqa: E402
from data.bios.generate import (ATTRS, NAME_SLOT, N_TEMPLATES, VALUE_SLOT, Person, load_people,  # noqa: E402
                                sample_plan, sentence_skeleton)
from data.bios.loader import FIXED, NAME, VALUE                         # noqa: E402

EN, RU, BI = 0, 1, 2
CLASS_NAMES = ('EN', 'RU', 'BI')
QTYPES = compose.QTYPES


def assign_classes(n, qa, bio, f, seed):
    out = np.full(n, -1, dtype=np.int8)
    for split, idx in ((0, np.asarray(qa)), (1, np.asarray(bio))):
        perm = np.random.default_rng([seed, 41, split]).permutation(idx)
        nb = int(round(f * len(perm)))
        ne = (len(perm) - nb) // 2
        out[perm[:nb]] = BI
        out[perm[nb:nb + ne]] = EN
        out[perm[nb + ne:]] = RU
    assert (out >= 0).all()
    return out


def ru_person(p):
    """ a Person whose name and values are the Russian forms (for the phase-0 estimator's prompts) """
    w = [x for x, _ in lang.name_words(p)]
    return Person(pid=p.pid, first=w[0], middle=w[1], last=w[2], gender=p.gender,
                  values={a: lang.value_ru(p, a) for a in ATTRS})


def year(p):
    return int(p.values['birth_date'].rsplit(' ', 1)[1])


class PairSampler:
    """ question pairs inside a group of people, with the stand's conventions (data/bios/compose.sample_pairs) """

    def __init__(self, people, group, tag, avoid=()):
        self.people, self.group, self.tag = people, np.asarray(group), tag
        self.avoid = set(avoid)
        self.years = np.array([year(people[i]) for i in self.group])
        self.pools = {}
        for qtype, attr in (('same_city', 'work_city'), ('same_birth', 'birth_city')):
            d = {}
            for i in self.group:
                d.setdefault(people[i].values[attr], []).append(int(i))
            self.pools[qtype] = [v for v in d.values() if len(v) >= 2]

    def _same_tag(self, i, j):
        a, b = self.tag[i], self.tag[j]
        if isinstance(a, tuple):                    # asked in both languages: the first tokens must differ in each
            return any(x == y for x, y in zip(a, b))
        return a == b

    def sample(self, rng, n):
        out = []
        while len(out) < n:
            qtype = QTYPES[int(rng.integers(len(QTYPES)))]
            pool = self.pools.get(qtype)
            if pool and rng.random() < 0.5:
                g = pool[int(rng.integers(len(pool)))]
                a, b = rng.choice(len(g), size=2, replace=False)
                i, j = g[int(a)], g[int(b)]
            else:
                a, b = rng.integers(len(self.group), size=2)
                if a == b:
                    continue
                i, j = int(self.group[a]), int(self.group[b])
            if qtype == 'older' and (year(self.people[i]) == year(self.people[j]) or self._same_tag(i, j)):
                continue
            key = (min(i, j), max(i, j), qtype)
            if key in self.avoid:
                continue
            if rng.random() < 0.5:
                i, j = j, i
            out.append((i, j, qtype))
        return out


def question(people, i, j, qtype, language):
    if language == EN:
        q, a = compose.question_text(qtype, people[i], people[j])
    else:
        q, a = lang.question_text(qtype, people[i], people[j])
    return q, a


class BiosRuData:
    """ The loader interface of data/bios/loader.BiosData (epoch_tokens, eot, block_size, people, tok, skeletons, name_ids,
    meta) for bioS-RU. As the phase-0 estimator's data it is the ENGLISH view; `view(RU)` gives the Russian one. """

    def __init__(self, data_dir, block_size=512):
        self.dir = data_dir
        self.block_size = block_size
        self.people, self.meta = load_people(data_dir)
        self.cfg = json.load(open(os.path.join(data_dir, 'bios_ru.json')))
        self.lang = np.load(os.path.join(data_dir, 'lang.npy'))
        self.qa = np.load(os.path.join(data_dir, 'qa_people.npy'))
        self.bio = np.load(os.path.join(data_dir, 'bio_only.npy'))
        self.tok = RuBPETokenizer.load(os.path.join(data_dir, 'tokenizer.json'))
        self.eot = self.tok.eot_id
        self.vocab_size = self.tok.vocab_size
        self.q_per_epoch = int(self.cfg['questions_per_epoch'])
        self.seed = int(self.cfg['question_seed'])
        enc = lambda s: np.array(self.tok.encode(s), dtype=np.int32)
        self._enc = enc
        P = self.people
        self.name_ids = [enc(' ' + p.name) for p in P]                  # the English view (estimator)
        self.name_ids_ru = {c: [enc(' ' + lang.name_ru(p, c)) for p in P] for c in lang.CASES}
        self.value_ids = [{a: enc(' ' + p.values[a] + '.') for a in ATTRS} for p in P]
        self.value_ids_ru = [{a: enc(' ' + lang.value_ru(p, a) + '.') for a in ATTRS} for p in P]
        self.skeletons, self.skeletons_ru = {}, {}
        for a in ATTRS:
            for t in range(N_TEMPLATES):
                for opening in (False, True):
                    for g in (0, 1):
                        self.skeletons[(a, t, opening, g)] = self._items(sentence_skeleton(a, t, opening, g))
                        self.skeletons_ru[(a, t, opening, g)] = self._items(lang.sentence_skeleton(a, t, opening, g))
        avoid = set()
        for c in CLASS_NAMES:
            path = os.path.join(data_dir, f'eval_qa_{c}_en.jsonl')
            if os.path.exists(path):
                for r in map(json.loads, open(path)):
                    avoid.add((min(r['i'], r['j']), max(r['i'], r['j']), r['type']))
        qa = set(self.qa.tolist())
        en_group = [i for i in range(len(P)) if i in qa and self.lang[i] in (EN, BI)]
        ru_group = [i for i in range(len(P)) if i in qa and self.lang[i] in (RU, BI)]
        self.samplers = {EN: PairSampler(P, en_group, [int(x[0]) for x in self.name_ids], avoid),
                         RU: PairSampler(P, ru_group, [int(x[0]) for x in self.name_ids_ru['nom']], avoid)}

    def _items(self, parts):
        assert parts[-1] == '.' and parts[-2] is VALUE_SLOT
        items, pending = [], []
        for part in parts[:-1]:
            if part is NAME_SLOT or isinstance(part, tuple) or part is VALUE_SLOT:
                if pending:
                    items.append((FIXED, self._enc(''.join(pending))))
                    pending = []
                if part is VALUE_SLOT:
                    items.append((VALUE, None))
                else:
                    items.append((NAME, part[1] if isinstance(part, tuple) else 'nom'))
            else:
                pending.append(part)
        assert not pending
        return items

    def bio_ids(self, k, plan, language):
        p = self.people[k]
        sk = self.skeletons if language == EN else self.skeletons_ru
        vals = self.value_ids[k] if language == EN else self.value_ids_ru[k]
        pieces = []
        for i, (attr, tidx) in enumerate(plan):
            for kind, x in sk[(attr, tidx, i == 0, p.gender)]:
                if kind == NAME:
                    pieces.append(self.name_ids[k] if language == EN else self.name_ids_ru[x][k])
                elif kind == VALUE:
                    pieces.append(vals[attr])
                else:
                    pieces.append(x)
        return np.concatenate(pieces)

    def bio_language(self, k, epoch):
        c = int(self.lang[k])
        return c if c != BI else (epoch + k) % 2

    def epoch_questions(self, epoch):
        """ [(i, j, qtype, language)] of the epoch -- deterministic in (question_seed, epoch) """
        rng = np.random.default_rng([self.seed, 7000, epoch])
        langs = (rng.random(self.q_per_epoch) < 0.5).astype(int)            # 0 EN, 1 RU
        out = []
        for language in (EN, RU):
            n = int((langs == language).sum())
            out += [(i, j, t, language) for i, j, t in self.samplers[language].sample(rng, n)]
        order = rng.permutation(len(out))
        return [out[k] for k in order]

    def epoch_tokens(self, rng, epoch=0):
        n_bio = len(self.people)
        qs = self.epoch_questions(epoch)
        order = rng.permutation(n_bio + len(qs))
        eot = np.array([self.eot], dtype=np.int32)
        pieces = []
        for k in order:
            pieces.append(eot)
            k = int(k)
            if k < n_bio:
                pieces.append(self.bio_ids(k, sample_plan(rng), self.bio_language(k, epoch)))
            else:
                i, j, t, language = qs[k - n_bio]
                q, a = question(self.people, i, j, t, language)
                pieces.append(self._enc(q + a))
        return np.concatenate(pieces)

    def view(self, language):
        """ the estimator's data in one language (people with Russian names and values for RU) """
        if language == EN:
            return self
        v = _View()
        v.tok, v.meta, v.dir = self.tok, self.meta, self.dir
        v.people = [ru_person(p) for p in self.people]
        v.name_ids = self.name_ids_ru['nom']
        v.skeletons = self.skeletons_ru
        return v


class _View:
    pass


# ---------------------------------------------------------------- building

def tokenizer_corpus(people, seed=1, n_people=20000, exposures=2, n_questions=20000):
    rng = np.random.default_rng([seed, 55])
    idx = rng.choice(len(people), size=min(n_people, len(people)), replace=False)
    texts = []
    for e in range(exposures):
        r = np.random.default_rng([seed, 56, e])
        for k in idx:
            p = people[int(k)]
            plan = sample_plan(r)
            from data.bios.generate import bio_parts
            texts.append(''.join(bio_parts(p, plan)))
            texts.append(''.join(lang.bio_parts(p, plan)))
    for _ in range(n_questions):
        i, j = (int(x) for x in rng.choice(len(people), size=2, replace=False))
        t = QTYPES[int(rng.integers(3))]
        texts.append(''.join(compose.question_text(t, people[i], people[j])))
        texts.append(''.join(lang.question_text(t, people[i], people[j])))
    return texts


def write_eval(out_dir, people, lang_arr, idx_pool, tag_en, tag_ru, name, n, seed):
    """ per class: n pairs among the class's people of the pool, asked in both languages """
    out = {}
    for c in (EN, RU, BI):
        grp = [int(i) for i in idx_pool if lang_arr[i] == c]
        if len(grp) < 4:
            continue
        both = [(tag_en[k], tag_ru[k]) for k in range(len(people))]
        s = PairSampler(people, grp, both)
        triples = s.sample(np.random.default_rng([seed, 9, c]), n)
        for language, l in ((EN, 'en'), (RU, 'ru')):
            rows = []
            for i, j, t in triples:
                q, a = question(people, i, j, t, language)
                rows.append({'q': q, 'a': a, 'type': t, 'i': i, 'j': j, 'city': None, 'class': CLASS_NAMES[c],
                             'lang': l})
            with open(os.path.join(out_dir, f'{name}_{CLASS_NAMES[c]}_{l}.jsonl'), 'w') as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + '\n')
        out[CLASS_NAMES[c]] = len(triples)
    return out


def build(old_dir, f, out_dir=None, class_seed=1, question_seed=1, n_eval=5000):
    out_dir = out_dir or f"{os.path.normpath(old_dir)}_ru{int(round(100 * f)):02d}"
    os.makedirs(out_dir, exist_ok=True)
    tok_path = f"{os.path.normpath(old_dir)}_rutok.json"
    assert os.path.exists(tok_path), f'train the joint tokenizer first: {tok_path}'
    for fn in ('persons.jsonl', 'meta.json', 'qa_people.npy', 'bio_only.npy'):
        shutil.copyfile(os.path.join(old_dir, fn), os.path.join(out_dir, fn))
    shutil.copyfile(tok_path, os.path.join(out_dir, 'tokenizer.json'))
    people, meta = load_people(old_dir)
    qa, bio = np.load(os.path.join(old_dir, 'qa_people.npy')), np.load(os.path.join(old_dir, 'bio_only.npy'))
    cls = assign_classes(len(people), qa, bio, f, class_seed)
    np.save(os.path.join(out_dir, 'lang.npy'), cls)
    cm = json.load(open(os.path.join(old_dir, 'compose_meta.json')))
    tok = RuBPETokenizer.load(tok_path)
    tag_en = [tok.encode(' ' + p.name)[0] for p in people]
    tag_ru = [tok.encode(' ' + lang.name_ru(p))[0] for p in people]
    ev = write_eval(out_dir, people, cls, bio, tag_en, tag_ru, 'eval_pairs', n_eval, 1001)
    eq = write_eval(out_dir, people, cls, qa, tag_en, tag_ru, 'eval_qa', n_eval, 2001)
    cfg = {'f': f, 'class_seed': class_seed, 'question_seed': question_seed,
           'questions_per_epoch': cm['n_per_epoch'], 'old_stand': os.path.basename(os.path.normpath(old_dir)),
           'classes': {CLASS_NAMES[c]: {'qa': int(((cls == c) & np.isin(np.arange(len(people)), qa)).sum()),
                                        'bio_only': int(((cls == c) & np.isin(np.arange(len(people)), bio)).sum())}
                       for c in (EN, RU, BI)},
           'eval_pairs': ev, 'eval_qa': eq}
    with open(os.path.join(out_dir, 'bios_ru.json'), 'w') as fo:
        json.dump(cfg, fo, indent=1, ensure_ascii=False)
    return out_dir, cfg


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('tokenizer', 'build'))
    ap.add_argument('old_stand')
    ap.add_argument('--f', type=float, default=0.25)
    ap.add_argument('--vocab', type=int, default=8192)
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    if a.cmd == 'tokenizer':
        people, meta = load_people(a.old_stand)
        texts = tokenizer_corpus(people, meta['seed'])
        tok = RuBPETokenizer.train(texts, a.vocab)
        path = a.out or f"{os.path.normpath(a.old_stand)}_rutok.json"
        tok.save(path)
        en = [len(tok.encode(t)) + 1 for t in texts[0:4000:2]]
        ru = [len(tok.encode(t)) + 1 for t in texts[1:4000:2]]
        print(json.dumps({'tokenizer': path, 'vocab': tok.vocab_size, 'bio_tokens_en': float(np.mean(en)),
                          'bio_tokens_ru': float(np.mean(ru)), 'ratio_ru_en': float(np.mean(ru) / np.mean(en))}))
        return 0
    out, cfg = build(a.old_stand, a.f, a.out)
    print(out, json.dumps(cfg, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
