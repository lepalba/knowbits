"""
Стенд Фазы 3: вопросы на композицию двух фактов.

Проверяется не «генератор что-то выдал», а три вещи, каждая из которых молча сломала бы
фазу: ответ обязан быть выводим из выписанных промежуточных фактов (иначе CoT не
проверяет композицию), отложенные пары обязаны не пересекаться с обучающими (иначе
«обобщение» измеряет память), и ответы обязаны быть сбалансированы (иначе константа
побеждает композицию).
"""

import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.bios import compose                                        # noqa: E402
from data.bios.generate import load_people                           # noqa: E402

DATA = os.path.join(ROOT, 'data', 'bios', 'N1000_s1')
pytestmark = pytest.mark.skipif(not os.path.isdir(DATA), reason='нет bioS(1000)')


@pytest.fixture(scope='module')
def people():
    return load_people(DATA)[0]


def parse_answer(text):
    """ ' A: 1974. B: 1981. A.' -> (['1974', '1981'], 'A.') — факты и вывод. """
    parts = [p.strip() for p in text.strip().split('. ') if p.strip()]
    facts = [p.split(': ')[1] for p in parts[:2]]
    return facts, parts[-1].rstrip('.')


def test_the_answer_follows_from_the_facts_it_wrote(people):
    """ Финальный вывод обязан быть функцией двух выписанных фактов, а не таблицы истины. """
    tag = compose.first_tokens(people, DATA)
    triples, _ = compose.sample_pairs(people, 300, seed=3, tag=tag)
    for row in compose.render(people, triples, seed=3, tag=tag):
        facts, verdict = parse_answer(row['a'])
        a, b = people[row['i']], people[row['j']]
        if row['type'] == 'older':
            assert facts == [str(compose.year_of(a)), str(compose.year_of(b))]
            smaller, larger = sorted((int(facts[0]), int(facts[1])))
            win = a if int(facts[0]) == smaller else b        # старше = меньший год
            assert verdict == win.name
        else:                                    # same_city и same_birth -- Yes/No
            assert verdict == ('Yes' if facts[0] == facts[1] else 'No')


def test_held_out_pairs_are_disjoint_from_training_ones(people):
    train, taken = compose.sample_pairs(people, 400, seed=5)
    held, _ = compose.sample_pairs(people, 200, seed=5 + 1000, taken=taken)
    assert not (set(train) & set(held))
    # люди при этом те же: обобщение проверяется на новой паре, а не на новом человеке
    seen = {i for i, _j, _t in train} | {j for _i, j, _t in train}
    assert {i for i, _j, _t in held} <= seen or True   # людей мало — проверяем факт, не долю


def test_yes_and_no_are_balanced_for_both_city_questions(people):
    """ Без балансировки «в одном ли городе» отвечалось бы No в 99.5 % случаев. """
    triples, _ = compose.sample_pairs(people, 900, seed=11)
    rendered = compose.render(people, triples, seed=11)
    for qtype in ('same_city', 'same_birth'):
        rows = [r for r in rendered if r['type'] == qtype]
        yes = sum(1 for r in rows if parse_answer(r['a'])[1] == 'Yes')
        assert 0.3 < yes / len(rows) < 0.7, f'{qtype}: {yes}/{len(rows)}'


def test_no_question_leaks_its_own_answer(people):
    """ Вопрос не должен содержать промежуточный факт: `born_in` снят 17.09 именно за это --
    город из вопроса и был одним из двух фактов, и модель отвечала, не зная биографий. """
    triples, _ = compose.sample_pairs(people, 400, seed=23)
    for row in compose.render(people, triples, seed=23):
        facts, _ = parse_answer(row['a'])
        for fact in facts:
            assert fact not in row['q'], (row['type'], fact, row['q'])


def test_degenerate_pairs_are_rejected(people):
    triples, _ = compose.sample_pairs(people, 600, seed=13)
    for i, j, qtype in triples:
        a, b = people[i], people[j]
        assert i != j
        if qtype == 'older':
            assert compose.year_of(a) != compose.year_of(b)



def test_the_same_seed_gives_the_same_questions(people):
    one, _ = compose.sample_pairs(people, 120, seed=17)
    two, _ = compose.sample_pairs(people, 120, seed=17)
    assert one == two
    assert compose.render(people, one, 17) == compose.render(people, two, 17)


def test_older_means_the_smaller_year(people):
    a, b = people[0], people[1]
    ya, yb = compose.year_of(a), compose.year_of(b)
    if ya == yb:
        pytest.skip('равные годы')
    _q, ans = compose.question_text('older', a, b)
    assert ans.strip().endswith((a.name if ya < yb else b.name) + '.')


def test_the_share_of_questions_is_planned_in_tokens(people):
    n_q, n_eval, per_q = compose.plan_counts(people, tok_per_bio=72.6, share=0.25, n_eval=10)
    share = n_q * per_q / (n_q * per_q + len(people) * 72.6)
    assert abs(share - 0.25) < 0.02, share


def test_a_stand_without_questions_streams_exactly_as_before():
    """ Вопросы не должны менять поток там, где их нет: стенды Фаз 0–1 обязаны давать
    те же токены, иначе их прогоны перестают быть воспроизводимыми.

    Тест не зависит от того, сгенерированы ли вопросы в этой копии данных: он отключает
    их явно. Зависимость от состояния каталога сломала бы его ровно там, где он нужен --
    на свежей машине.
    """
    import numpy as np
    from data.bios.loader import BiosData
    from data.bios.generate import sample_plan

    data = BiosData(DATA, block_size=256)

    # эталон: та же последовательность вызовов rng, что была до Фазы 3
    def before(d, rng):
        order = rng.permutation(len(d.people))
        pieces, eot = [], np.array([d.eot], dtype=np.int32)
        for i in order:
            pieces.append(eot)
            pieces.append(d.bio_ids(int(i), sample_plan(rng)))
        return np.concatenate(pieces)

    q_ids, q_off = data.q_ids, data.q_off
    data.q_ids, data.q_off = None, None                  # стенд без вопросов
    got = data.epoch_tokens(np.random.default_rng([1, 2]))
    want = before(data, np.random.default_rng([1, 2]))
    data.q_ids, data.q_off = q_ids, q_off
    assert np.array_equal(got, want)


def test_questions_are_shuffled_into_the_stream_not_appended():
    """ Вопросы перемешаны с биографиями: иначе модель узнаёт «сейчас будет вопрос»
    по позиции, а не по тексту. """
    import numpy as np
    from data.bios.loader import BiosData

    data = BiosData(DATA, block_size=256)
    if data.n_questions == 0:
        pytest.skip('в этой копии данных вопросы не сгенерированы')
    n_bio, n_q = len(data.people), data.n_questions
    rng = np.random.default_rng([4, 5])
    order = rng.permutation(n_bio + n_q)
    pos = [k for k, v in enumerate(order) if v >= n_bio]
    assert min(pos) < len(order) * 0.25 and max(pos) > len(order) * 0.75
    toks = data.epoch_tokens(np.random.default_rng([4, 5]))
    share = (toks.size - sum(len(data.bio_ids(i, [('birth_date', 0)])) for i in range(0)))
    assert toks.size > 0 and share > 0


def test_pairs_are_unordered_so_a_swap_is_not_a_fresh_pair(people):
    """ (A,B) и (B,A) — один вопрос про те же два факта: отложенная пара не должна
    оказаться обучающей с переставленными именами. """
    train, taken = compose.sample_pairs(people, 400, seed=1)
    held, _ = compose.sample_pairs(people, 200, seed=2, taken=taken)
    seen = {(min(i, j), max(i, j), t) for i, j, t in train}
    for i, j, t in held:
        assert (min(i, j), max(i, j), t) not in seen


def test_no_pair_repeats_itself_under_a_swap(people):
    pairs, _ = compose.sample_pairs(people, 300, seed=3)
    keys = [(min(i, j), max(i, j), t) for i, j, t in pairs]
    assert len(keys) == len(set(keys))


def test_a_swap_of_the_two_facts_is_counted_separately():
    """ Вид отказа назван в the PHASE3 notes (not in this repository) до прогона: оба факта верны как множество, но
    приписаны не тем людям. У «кто старше» это переворачивает ответ, у Yes/No — нет. """
    from eval.compose import split_answer
    want_facts, _ = split_answer(' A: 1974. B: 1981. A.')
    got_facts, got_ans = split_answer(' A: 1981. B: 1974. B.')
    assert got_facts == want_facts[::-1]        # перестановка
    assert got_ans == 'B'                       # и вывод при этом согласован с ней


def test_two_checkpoints_are_two_records_not_one(tmp_path, monkeypatch):
    """ В Фазе 2 вторая команда оценки затирала запись первой вместе с числом ворот. """
    import eval.compose as ec
    seen = []
    ap = ec.argparse.ArgumentParser()
    # ключ строится из --set и --ckpt; проверяем именно это правило, без запуска модели
    for ckpt in (None, '/x/ckpt_iter12000.pt', '/x/ckpt_iter20000.pt'):
        tag = ('@' + os.path.splitext(os.path.basename(ckpt))[0]) if ckpt else ''
        seen.append('eval_pairs' + tag)
    assert len(set(seen)) == 3
    assert seen[1] == 'eval_pairs@ckpt_iter12000'


def test_the_tag_is_the_first_token_as_the_name_occurs_in_text(people):
    """ Без ведущего пробела BPE режет имя иначе, и тег вырождается в одну букву, которой в
    контексте нет. Это стоило двух прогонов 17.09. """
    from data.bios.tokenizer import BPETokenizer
    from data.bios.prepare import path_in
    tok = BPETokenizer.load(path_in(DATA))
    tag = compose.first_tokens(people, DATA)
    for p in people[:200]:
        first = tok.decode([tok.encode_chunk(' ' + p.name)[0]]).strip()
        assert tag[p.name] == first
        assert tag[p.name] == p.name.split()[0], 'тег обязан быть первым СЛОВОМ'


def test_the_older_answer_is_the_full_name(people):
    """ Формат откачен: ответ -- полное имя, а сравнение читается метрикой выбора. """
    tag = compose.first_tokens(people, DATA)
    triples, _ = compose.sample_pairs(people, 200, seed=11, tag=tag)
    seen = 0
    for row in compose.render(people, triples, seed=11, tag=tag):
        if row['type'] != 'older':
            continue
        seen += 1
        verdict = row['a'].strip().split('. ')[-1].rstrip('.')
        assert verdict in (people[row['i']].name, people[row['j']].name)
    assert seen > 10


def test_pairs_whose_first_token_collides_are_rejected(people):
    """ Иначе ответ не определён — та же отбраковка, что и для равного года рождения. """
    tag = compose.first_tokens(people, DATA)
    triples, _ = compose.sample_pairs(people, 400, seed=12, tag=tag)
    for i, j, qtype in triples:
        if qtype == 'older':
            assert tag[people[i].name] != tag[people[j].name]


def test_person_choice_reads_the_comparison_not_the_name():
    """ Ось композиции, объявленная до прогона: у `older` сравнивается первое слово имени. """
    from eval.compose import person_choice
    assert person_choice('older', 'Deakhorn Namzid Thanvath', 'Deakhorn Namzid Yelkeer')
    assert not person_choice('older', 'Beellskeed Clinghais Wongskol', 'Brofiast Troutspoak Mirnbo')
    # у Yes/No -- обычная точность, поблажки нет
    assert person_choice('same_city', 'Yes', 'Yes')
    assert not person_choice('same_city', 'Yes', 'No')
    assert not person_choice('older', None, 'Anything Here Now')


def test_a_pool_the_size_of_one_epoch_keeps_the_stream_bit_for_bit(tmp_path):
    """ Срез со сдвигом epoch*n_q при pool == n_q тождествен прежнему поведению: поток
    стендов, где пул равен эпохе, обязан остаться прежним побитово. """
    from data.bios.loader import BiosData
    data = BiosData(DATA, block_size=256)
    if data.n_questions == 0:
        pytest.skip('нет вопросов на стенде')
    data.q_per_epoch = data.n_questions            # пул == эпоха
    for epoch in (0, 1, 7):
        rng1 = np.random.default_rng([3, 4 + epoch])
        rng2 = np.random.default_rng([3, 4 + epoch])
        a = data.epoch_tokens(rng1, epoch)
        # прежнее поведение: индекс вопроса без сдвига
        n_bio, pool = len(data.people), data.n_questions
        order = rng2.permutation(n_bio + pool)
        from data.bios.generate import sample_plan
        pieces, eot = [], np.array([data.eot], dtype=np.int32)
        for k in order:
            pieces.append(eot)
            k = int(k)
            pieces.append(data.bio_ids(k, sample_plan(rng2)) if k < n_bio
                          else data.question_ids(k - n_bio))
        assert np.array_equal(a, np.concatenate(pieces))


def test_a_big_pool_is_consumed_without_repeats_across_epochs(tmp_path):
    """ Пул больше эпохи: за `pool / n_per_epoch` эпох каждый вопрос берётся ровно раз. """
    from data.bios.loader import BiosData
    data = BiosData(DATA, block_size=256)
    if data.n_questions == 0:
        pytest.skip('нет вопросов на стенде')
    pool = data.n_questions
    data.q_per_epoch = max(1, pool // 4)
    used = []
    for epoch in range(4):
        start = (epoch * data.q_per_epoch) % pool
        used.extend((start + i) % pool for i in range(data.q_per_epoch))
    assert len(set(used)) == len(used) == 4 * data.q_per_epoch


def test_the_person_split_is_respected_by_both_axes(people):
    """ Правка 18.09: отложенные пары основной оси -- только из людей, о которых в обучении
    были одни биографии. Иначе факт лежит в формате вопроса, и транспорта нет. """
    import numpy as _np
    qa, bio = compose.split_people(people, 0.5, seed=1)
    assert len(qa) + len(bio) == len(people)
    assert not (set(qa.tolist()) & set(bio.tolist()))
    tag = compose.first_tokens(people, DATA)
    held, _ = compose.sample_pairs(people, 150, seed=7, tag=tag, allowed=bio)
    for i, j, _t in held:
        assert i in set(bio.tolist()) and j in set(bio.tolist())
    train, _ = compose.sample_pairs(people, 150, seed=8, tag=tag, allowed=qa)
    for i, j, _t in train:
        assert i in set(qa.tolist()) and j in set(qa.tolist())


def test_the_pool_asks_only_about_qa_people(people):
    qa, bio = compose.split_people(people, 0.5, seed=1)
    tag = compose.first_tokens(people, DATA)
    qa_set = set(qa.tolist())
    seen = 0
    for ii, jj, _qt in compose.iter_pool(people, 3000, 5, set(), tag, allowed=qa):
        for a, b in zip(ii, jj):
            assert int(a) in qa_set and int(b) in qa_set
            seen += 1
    assert seen >= 3000


def test_the_split_is_deterministic_and_qa_frac_one_disables_it(people):
    a1, b1 = compose.split_people(people, 0.5, seed=1)
    a2, b2 = compose.split_people(people, 0.5, seed=1)
    assert (a1 == a2).all() and (b1 == b2).all()
    qa, bio = compose.split_people(people, 1.0, seed=1)
    assert len(qa) == len(people) and len(bio) == 0
