"""
Step 6 (the BIOS_RU notes (not in this repository) 1.1-1.3, section 7 item 3): the bioS-RU wrapper -- the Russian biography parses back into
(person, attribute, value) without loss; the joint tokenizer is the stand's one on ASCII and concatenates at pre-token
boundaries; and THE KEY TEST of the stand (1.2): in the rendered training stream no EN person appears in a Russian question and
no RU person in an English one.
"""

import json
import os
import re
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.bios_ru import lang                                                 # noqa: E402
from data.bios_ru import stand as rs                                          # noqa: E402
from data.bios_ru.tokenizer import RuBPETokenizer, pre_tokenize                # noqa: E402
from data.bios import compose                                            # noqa: E402
from data.bios.generate import bio_parts, load_people, sample_plan, write_dataset   # noqa: E402
from data.bios.tokenizer import pre_tokenize as pre_tokenize_en           # noqa: E402

N = 300


@pytest.fixture(scope='module')
def ru_stand(tmp_path_factory):
    old = str(tmp_path_factory.mktemp('old'))
    write_dataset(old, N, seed=1)
    people, _ = load_people(old)
    qa, bio = compose.split_people(people, 0.5, 1)
    np.save(os.path.join(old, 'qa_people.npy'), qa)
    np.save(os.path.join(old, 'bio_only.npy'), bio)
    json.dump({'n_per_epoch': 120}, open(os.path.join(old, 'compose_meta.json'), 'w'))
    tok = RuBPETokenizer.train(rs.tokenizer_corpus(people, 1, n_people=N, exposures=2, n_questions=300), 2000)
    tok.save(f'{os.path.normpath(old)}_rutok.json')
    out, cfg = rs.build(old, 0.25, n_eval=60)
    return out, cfg, people


def test_a_russian_biography_parses_back_without_loss(ru_stand):
    _, _, people = ru_stand
    rng = np.random.default_rng(0)
    forms = lang.name_forms(people)
    for k in range(0, N, 7):
        plan = sample_plan(rng)
        text = ''.join(lang.bio_parts(people[k], plan))
        got = lang.parse_bio(text, people, forms)
        assert got == [(k, a, people[k].values[a]) for a, _ in plan]


def test_oblique_cases_are_in_the_stand():
    assert all(sum('{O:' in f for f in lang.FRAMES_RU[a]) == 3 for a in lang.FRAMES_RU)   # p_obl = 0.3
    assert lang.decline('Смит', 'm', 'gen') == 'Смита' and lang.decline('Смит', 'm', 'dat') == 'Смиту'
    assert lang.decline('Анна', 'f', 'gen') == 'Анны' and lang.decline('Анна', 'f', 'dat') == 'Анне'
    assert lang.decline('Смит', 'f', 'gen') == 'Смит' and lang.decline('Ли', 'm', 'gen') == 'Ли'
    assert lang.date_ru('September 19, 1951') == '19 сентября 1951 года'


def test_the_tokenizer_is_the_stands_on_ascii_and_concatenates(ru_stand):
    out, _, people = ru_stand
    d = rs.BiosRuData(out, block_size=128)
    rng = np.random.default_rng(1)
    for k in range(0, N, 11):
        plan = sample_plan(rng)
        en = ''.join(bio_parts(people[k], plan))
        assert pre_tokenize(en) == pre_tokenize_en(en)
        assert d.bio_ids(k, plan, rs.EN).tolist() == d.tok.encode(en)
        ru = ''.join(lang.bio_parts(people[k], plan))
        assert d.bio_ids(k, plan, rs.RU).tolist() == d.tok.encode(ru)


def _docs(d, tokens):
    cut = np.flatnonzero(tokens == d.eot)
    return [d.tok.decode(tokens[a + 1:b].tolist()) for a, b in zip(cut, list(cut[1:]) + [len(tokens)])]


QSTART = ('Who is older', 'Do ', 'Were ', 'Кто старше', 'Работают ли', 'Родились ли')


def test_key_no_question_on_the_other_language_for_en_and_ru_people(ru_stand):
    """ spec 1.2: cross-language pairs in training only through BI people -- checked on the RENDERED stream """
    out, _, people = ru_stand
    d = rs.BiosRuData(out, block_size=128)
    en_names = {p.name: i for i, p in enumerate(people)}
    ru_names = {lang.name_ru(p, c): i for i, p in enumerate(people) for c in lang.CASES}
    seen = {rs.EN: set(), rs.RU: set()}
    n_q = {rs.EN: 0, rs.RU: 0}
    for e in range(6):
        for doc in _docs(d, d.epoch_tokens(np.random.default_rng([1, 1000 + e]), e)):
            is_q = doc.strip().startswith(QSTART)
            cyr = bool(re.search('[А-Яа-я]', doc))
            if not is_q:
                # biographies: EN people only in English, RU only in Russian
                names = ru_names if cyr else en_names
                who = {i for n, i in names.items() if n in doc}
                assert len(who) == 1
                c = int(d.lang[who.pop()])
                assert c == rs.BI or c == (rs.RU if cyr else rs.EN)
                continue
            language = rs.RU if cyr else rs.EN
            n_q[language] += 1
            names = ru_names if cyr else en_names
            who = {i for n, i in names.items() if n in doc}
            assert len(who) == 2, doc
            for i in who:
                assert i in set(d.qa.tolist())
                assert int(d.lang[i]) in (rs.BI, language), (doc, rs.CLASS_NAMES[int(d.lang[i])])
                seen[language].add(i)
    assert n_q[rs.EN] > 0 and n_q[rs.RU] > 0
    bi_both = {i for i in seen[rs.EN] & seen[rs.RU] if d.lang[i] == rs.BI}
    assert bi_both                                             # BI people carry both languages


def test_bi_people_get_half_of_their_exposures_in_each_language(ru_stand):
    out, _, _ = ru_stand
    d = rs.BiosRuData(out, block_size=128)
    bi = np.flatnonzero(d.lang == rs.BI)
    langs = np.array([[d.bio_language(int(k), e) for e in range(10)] for k in bi])
    assert (langs.mean(1) == 0.5).all()
    assert all(d.bio_language(int(k), e) == rs.EN for k in np.flatnonzero(d.lang == rs.EN)[:20] for e in range(5))


def test_eval_sets_ask_the_same_pairs_in_both_languages(ru_stand):
    out, cfg, _ = ru_stand
    d = rs.BiosRuData(out, block_size=128)
    bio = set(d.bio.tolist())
    for c in ('EN', 'RU', 'BI'):
        en = [json.loads(l) for l in open(os.path.join(out, f'eval_pairs_{c}_en.jsonl'))]
        ru = [json.loads(l) for l in open(os.path.join(out, f'eval_pairs_{c}_ru.jsonl'))]
        assert [(r['i'], r['j'], r['type']) for r in en] == [(r['i'], r['j'], r['type']) for r in ru]
        assert all(r['i'] in bio and r['j'] in bio and rs.CLASS_NAMES[int(d.lang[r['i']])] == c for r in en)
        from eval.compose import split_answer
        assert split_answer(ru[0]['a'])[1] is not None
    counts = cfg['classes']
    assert counts['EN']['qa'] == counts['RU']['qa'] and counts['BI']['bio_only'] == round(0.25 * len(d.bio))
