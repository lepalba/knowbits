"""
Вопросы на композицию двух фактов поверх bioS (§ «Стенд» в `the PHASE3 notes (not in this repository)`).

    python data/bios/compose.py --data data/bios/N100000_s1 --seed 1

Три типа, ответ — CoT с явными промежуточными фактами (Part 3.2: без CoT композиция не
выучивается). Промежуточные факты — это ровно те два значения, которые надо достать из
памяти; финальный ответ — одно сравнение над ними:

    Who is older, A, or B? A: 1974. B: 1981. A.
    Do A and B work in the same city? A: Boston. B: Boston. Yes.
    Were A and B born in the same city? A: Denver. B: Kirkfield. No.

**Решения, которых нет в спецификации, приняты здесь и названы.**

1. *Баланс ответов 50/50 в каждом типе.* Случайная пара почти никогда не работает в одном
   городе (200 городов), поэтому «Do A and B work in the same city?» на случайных парах имел
   бы ответ «No» в 99.5 % случаев, и модель выучила бы константу вместо композиции. Половина
   пар этого типа набирается из людей с общим `work_city`. Для двух других типов баланс
   получается сам: порядок имён в вопросе случаен.
2. *Вырожденные пары отбраковываются.* Равный год рождения делает «кто старше» без ответа;
   такие пары пересэмплируются. Вопросам Yes/No вырожденность не грозит: у них оба исхода
   осмысленны.
3. *Старше — меньший год.* Сравниваются только годы, а не полные даты: промежуточный факт
   в ответе — год, и сравнение должно быть выводимо из того, что выписано.
4. *Отложенные пары не пересекаются с обучающими, люди — те же.* Это и есть проверяемое
   обобщение: факты модель видела, конкретную пару — нет. Пересечение проверяется явно, а не
   предполагается: пары кладутся в `set` и разность берётся до рендера. **Ключ пары
   неупорядочен** (правка 17.09): (A,B) и (B,A) — один и тот же вопрос про те же два факта,
   и до правки отложенная пара с переставленными именами могла встретиться в обучении.
   Порядок имён в самом вопросе по-прежнему случаен — он и даёт баланс 50/50 у типа
   «кто старше».
5. *Доля вопросов задаётся в токенах, а не в штуках.* Биография — 72.6 токена, вопрос — около
   сорока, и «по два вопроса на человека» дало бы не ту долю, на которую рассчитан стенд.
   Число вопросов подбирается под `--share` (по умолчанию 0.25) по измеренной длине.
6a. *Ответ типа `older` — полное имя; сравнение читается метрикой выбора человека.*
   История правки записана, потому что она стоила двух прогонов. Сначала ответом было полное
   имя, и тип отвечал **хуже монеты**: 27.5 % при 46.6 % верных фактов — модель выбирала
   верного человека в 72.7 % случаев, а воспроизводила имя целиком в 17.9 %. Ответ привели к
   одному токену — и композиция обвалилась до 3.8 % на двух сидах подряд, потому что «первый
   токен» вычислялся **без ведущего пробела** и оказался буквой, которой в контексте нет
   (см. `first_tokens`). Формат откачен: ответ снова полное имя, а ось сравнения — метрика
   `person_choice` из `eval/compose.py`, объявленная до прогона. Пары с совпадающим первым
   токеном по-прежнему отбраковываются: без этого метрика не определена.

6. *Тип `born_in` снят по результатам калибровки 17.09.* Спецификация просила «Which of A or
   B was born in <city>?», но такой вопрос **содержит подсказку**: город из вопроса и есть
   один из двух промежуточных фактов. Калибровочный прогон переписывал его одному из двоих в
   30 случаях из 30 и отвечал верно в 60 %, зная при этом второй факт в 4 случаях из 30, —
   то есть отвечал, не извлекая знание. Вместо него симметричный `same_birth`: «Were A and B
   born in the same city?» требует обоих фактов и подсказки не даёт. Баланс Yes/No тот же
   50/50, набирается по индексу города рождения.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from data.bios.generate import load_people                              # noqa: E402

QTYPES = ('older', 'same_city', 'same_birth')

# Атрибут, который вопрос заставляет достать из памяти, по типу вопроса. Ровно он и кладётся
# в оракульный контекст руки R3 (the PHASE3B notes (not in this repository), H3b-3): контекст даёт те два факта, из
# которых складывается CoT, и ничего сверх них.
CTX_ATTR = {'older': 'birth_date', 'same_city': 'work_city', 'same_birth': 'birth_city'}


def ctx_template(index, seed):
    """ Номер шаблона предложения контекста для человека `index` -- детерминированно.

    В биографиях шаблон каждого предложения разыгрывается заново на каждой экспозиции, то
    есть «того самого» шаблона у человека нет. Контексту нужен один и тот же текст на всех
    показах, иначе к транспорту добавилась бы вторая переменная -- разнообразие формулировок
    контекста. Поэтому он выбирается один раз по (seed, человек).

    Диапазон -- открывающие шаблоны (`tidx < N_OPENING`): только они ставят подлежащим полное
    имя, а не местоимение. Предложение контекста стоит отдельно от биографии, и «He works in
    the city of Boston.» не назвало бы человека вовсе.
    """
    from data.bios.generate import N_OPENING
    return int(np.random.default_rng([seed, 101, int(index)]).integers(N_OPENING))


def ctx_sentence(people, index, attr, seed):
    """ Одно предложение биографии человека `index` про `attr`, как текст без ведущего пробела. """
    from data.bios.generate import sentence_parts
    parts = sentence_parts(people[index], attr, ctx_template(index, seed), opening=True)
    return ''.join(parts).strip()


def ctx_prefix(people, i, j, qtype, seed):
    """ Два предложения контекста -- по одному на человека, в порядке имён вопроса. """
    attr = CTX_ATTR[qtype]
    return (ctx_sentence(people, i, attr, seed) + ' '
            + ctx_sentence(people, j, attr, seed))


def year_of(person):
    return int(person.values['birth_date'].rsplit(' ', 1)[1])


def question_text(qtype, a, b, tag=None):
    """ (вопрос, ответ) как две строки; ответ — CoT с двумя фактами и выводом.

    `tag` — отображение имя -> первый токен имени, нужное только типу `older`: его ответ
    приводится к **одному токену**, как у двух других типов (правка 18.09, см. ниже).
    """
    na, nb = a.name, b.name
    if qtype == 'older':
        ya, yb = year_of(a), year_of(b)
        win = na if ya < yb else nb
        return (f"Who is older, {na}, or {nb}?", f" {na}: {ya}. {nb}: {yb}. {win}.")
    if qtype == 'same_city':
        ca, cb = a.values['work_city'], b.values['work_city']
        return (f"Do {na} and {nb} work in the same city?",
                f" {na}: {ca}. {nb}: {cb}. {'Yes' if ca == cb else 'No'}.")
    if qtype == 'same_birth':
        ca, cb = a.values['birth_city'], b.values['birth_city']
        return (f"Were {na} and {nb} born in the same city?",
                f" {na}: {ca}. {nb}: {cb}. {'Yes' if ca == cb else 'No'}.")
    raise ValueError(qtype)


def _city_index(people, attr='work_city'):
    idx = {}
    for i, p in enumerate(people):
        idx.setdefault(p.values[attr], []).append(i)
    return idx


def split_people(people, qa_frac=0.5, seed=1):
    """ (qa, bio_only) — индексы людей, о которых обучение задаёт вопросы, и остальных.

    Зачем разделение (правка 18.09, по Part 3.2). Без него вопросы обучения и вопросы оценки
    задаются об одних и тех же людях, и факт для ответа у модели лежит **в формате вопроса**,
    а не только в биографии: при пуле 60 млн каждый человек упомянут в ответах около шести
    тысяч раз, то есть столько же, сколько в биографиях за все экспозиции. Тогда «композиция»
    сводится к копированию двух заученных строк и сравнению — отсюда 99.9 % и потолок, и
    отсюда же отсутствие транспорта, который фаза хотела мерить.

    Подпись этого видна прямо в числах: у сида 3 канонический recall по биографиям 64.7 % при
    двухфактовом извлечении в вопросах 96.7 %; на N=100K было то же в миниатюре — пара по
    work_city 6.3 % при однофактовом 1.9 %. Знание в формате вопроса и знание в формате
    биографии — **разные хранилища**.

    После разделения отложенные пары берутся только из `bio_only`: факт существует у модели
    лишь в формате биографии, и его надо достать и перенести. Это и есть транспорт.
    """
    rng = np.random.default_rng([seed, 31])
    perm = rng.permutation(len(people))
    cut = int(round(len(people) * qa_frac))
    return np.sort(perm[:cut]), np.sort(perm[cut:])


def first_tokens(people, data_dir):
    """ имя -> его первый токен ТАК, КАК ИМЯ ВСТРЕЧАЕТСЯ В ТЕКСТЕ.

    Ведущий пробел обязателен, и это не косметика. Без него BPE режет имя иначе:
    `encode_chunk("Jaibeir Snosplol Triangtree")` даёт шесть токенов
    ['J','ai','b','eir',' Snosplol',' Triangtree'], а `encode_chunk(" Jaibeir ...")` — три,
    ровно как в биографии. Инвариант «имя — ровно 3 токена» верен; он просто не виден при
    кодировании без пробела.

    Чем это обошлось (17.09, третья калибровка): тегом стала одна заглавная буква из
    двадцати, 4.04 бита, и главное — токена `" D"` **нет в контексте**: имя там атомарный
    токен `" Drorngleik"`. Ответ требовал знать первую букву двадцати тысяч атомарных
    токенов, что из контекста не выводится. С ведущим пробелом тег — первое слово целиком,
    один токен у всех 20 000, 400 значений, 8.63 бита, совпадение у случайной пары 0.25 %.
    """
    from data.bios.tokenizer import BPETokenizer, path_in
    tok = BPETokenizer.load(path_in(data_dir))
    out = {}
    for p in people:
        ids = tok.encode_chunk(' ' + p.name)
        out[p.name] = tok.decode([ids[0]]).strip()
    return out


def sample_pairs(people, n, seed, taken=None, half_same_city=True, tag=None, allowed=None):
    """ n троек (i, j, qtype) без повторов и без вырожденных пар.

    `taken` — множество уже использованных (i, j, qtype), чтобы отложенные пары не совпали
    с обучающими. Возвращает список и то же множество, дополненное.
    """
    rng = np.random.default_rng([seed, 7])
    taken = set() if taken is None else set(taken)
    keep = None
    if allowed is not None:
        keep = np.zeros(len(people), dtype=bool)
        keep[np.asarray(allowed)] = True
    def _grp(attr):
        d = _city_index(people, attr)
        if keep is not None:
            d = {c: [i for i in v if keep[i]] for c, v in d.items()}
        return [v for v in d.values() if len(v) >= 2]
    pools = {'same_city': _grp('work_city'), 'same_birth': _grp('birth_city')}
    allow = None if allowed is None else np.asarray(allowed)
    out = []
    guard = 0
    while len(out) < n:
        guard += 1
        assert guard < 200 * n + 1000, 'не удаётся набрать пары: слишком мало людей'
        qtype = QTYPES[int(rng.integers(len(QTYPES)))]
        pool = pools.get(qtype)
        if pool and half_same_city and rng.random() < 0.5:
            group = pool[int(rng.integers(len(pool)))]
            i, j = (int(x) for x in rng.choice(len(group), size=2, replace=False))
            i, j = group[i], group[j]
        elif allow is None:
            i, j = (int(x) for x in rng.integers(len(people), size=2))
            if i == j:
                continue
        else:
            i, j = (int(allow[x]) for x in rng.integers(len(allow), size=2))
            if i == j:
                continue
        a, b = people[i], people[j]
        if qtype == 'older':
            if year_of(a) == year_of(b):
                continue
            # первый токен обязан различать двоих: иначе не определена МЕТРИКА выбора
            # человека, по которой читается композиция. Та же по духу отбраковка, что и для
            # равного года рождения, и по той же причине -- вопрос, на котором ось
            # сравнения не определена, не должен попасть ни в обучение, ни в отложенные.
            if tag is not None and tag[a.name] == tag[b.name]:
                continue

        # пара неупорядочена: (A,B) и (B,A) -- один и тот же вопрос про те же два факта,
        # и отложенная пара, встреченная в обучении с переставленными именами, была бы
        # утечкой. Ключ канонический, а порядок имён в вопросе разыгрывается при рендере.
        key = (min(i, j), max(i, j), qtype)
        if key in taken:
            continue
        taken.add(key)
        out.append((i, j, qtype))
    return out, taken


def render(people, triples, seed, tag=None, ctx_seed=None):
    """ [(вопрос, ответ, метаданные)] по тройкам.

    `ctx_seed is None` -- поведение Фазы 3 слово в слово; на этом стоит тест побитовой
    эквивалентности. При заданном сиде перед вопросом встают два предложения оракульного
    контекста (рука R3): `<bio A> <bio B> <вопрос>`, ответ не меняется.
    """
    rows = []
    for i, j, qtype in triples:
        a, b = people[i], people[j]
        q, ans = question_text(qtype, a, b, tag)
        if ctx_seed is not None:
            q = ctx_prefix(people, i, j, qtype, ctx_seed) + ' ' + q
        rows.append({'q': q, 'a': ans, 'type': qtype, 'i': i, 'j': j, 'city': None})
    return rows


def shuffled_context(people, rows, seed, ctx_seed):
    """ Контроль к R3 (eval-only): те же вопросы, контекст -- о случайных ДРУГИХ людях.

    Ожидание записано до прогона: κ падает к нулю, потому что модель пользуется контекстом,
    а не памятью. Если не падает -- R3 читает не контекст, и H3b-3 не засчитывается.
    Перемешиваются именно люди контекста, а не предложения: тип вопроса, атрибут и сам
    вопрос остаются теми же, иначе падение κ объяснялось бы сменой формата.
    """
    rng = np.random.default_rng([seed, 202])
    out = []
    for r in rows:
        attr = CTX_ATTR[r['type']]
        while True:
            a, b = (int(x) for x in rng.integers(len(people), size=2))
            if a != b and a not in (r['i'], r['j']) and b not in (r['i'], r['j']):
                break
        q = (ctx_sentence(people, a, attr, ctx_seed) + ' '
             + ctx_sentence(people, b, attr, ctx_seed) + ' ' + _strip_context(r['q']))
        out.append(dict(r, q=q, ctx_people=[a, b]))
    return out


def _strip_context(q):
    """ Вопрос без двух предложений контекста.

    Контекст -- ровно два предложения, вопрос -- одно, и все три кончаются на `. ` или `?`.
    Резать по последнему `. ` надёжнее, чем считать предложения с начала: в значениях
    атрибутов точек нет (проверено тестом), а в дате рождения -- запятая, не точка.
    """
    head, sep, tail = q.rpartition('. ')
    return tail if sep else q


def iter_pool(people, n, seed, avoid, tag, batch=1 << 20, allowed=None):
    """ Большой пул обучающих вопросов: чанки (i, j, qtype) по `batch`, векторно.

    Зачем отдельно от `sample_pairs`. При пуле в десятки миллионов множество `taken` весит
    гигабайты, а питоновский цикл по одной паре не успевает. Поэтому:

    * **дедупа внутри пула нет.** На 20 000 человек различных пар 6.0e8; при 60 млн draw
      ожидаемое число повторов около 3 млн, то есть ~5 % вопросов встретятся дважды. Это
      названо и измеряется (`pool_dup_rate` в мете), а не замолчано;
    * **отбраковка идёт только против отложенных пар.** Их пять тысяч, множество копеечное,
      и без этой отбраковки 10 % отложенных пар оказались бы в обучении -- при пуле,
      покрывающем десятую часть пространства пар, это уже не мелочь;
    * вырожденные пары (равный год у `older`, совпадающий первый токен у `older`) режутся
      так же, как в `sample_pairs`, иначе ось сравнения не определена;
    * половина пар типов про город по-прежнему берётся из людей с общим городом -- без этого
      ответ «No» был бы в 99.5 % вопросов.
    """
    rng = np.random.default_rng([seed, 11])
    years = np.array([year_of(p) for p in people])
    tags = np.array([tag[p.name] for p in people])
    pools = {'same_city': _city_index(people, 'work_city'),
             'same_birth': _city_index(people, 'birth_city')}
    # `allowed` -- подмножество людей, о которых вообще можно спрашивать (QA или bio-only).
    # Группы по городам режутся тем же множеством, иначе половина городских пар утекла бы
    # за границу разделения, и оно перестало бы что-либо значить.
    pick = None if allowed is None else np.asarray(allowed)
    if pick is not None:
        keep = np.zeros(len(people), dtype=bool)
        keep[pick] = True
        pools = {k: {c: [i for i in v if keep[i]] for c, v in d.items()}
                 for k, d in pools.items()}
    groups = {k: [np.array(v) for v in d.values() if len(v) >= 2] for k, d in pools.items()}
    got = 0
    while got < n:
        m = min(batch, (n - got) * 2 + 1000)
        qt = rng.integers(len(QTYPES), size=m)
        if pick is None:
            i = rng.integers(len(people), size=m)
            j = rng.integers(len(people), size=m)
        else:
            i = pick[rng.integers(len(pick), size=m)]
            j = pick[rng.integers(len(pick), size=m)]
        # половина городских пар -- из общего города
        for k, name in enumerate(QTYPES):
            g = groups.get(name)
            if not g:
                continue
            sel = np.flatnonzero((qt == k) & (rng.random(m) < 0.5))
            if sel.size:
                which = rng.integers(len(g), size=sel.size)
                for pos, w in zip(sel, which):
                    grp = g[w]
                    a, b = rng.choice(len(grp), size=2, replace=False)
                    i[pos], j[pos] = grp[a], grp[b]
        ok = i != j
        is_old = qt == QTYPES.index('older')
        ok &= ~(is_old & (years[i] == years[j]))
        ok &= ~(is_old & (tags[i] == tags[j]))
        i, j, qt = i[ok], j[ok], qt[ok]
        keep = [k for k in range(i.size)
                if (min(int(i[k]), int(j[k])), max(int(i[k]), int(j[k])), QTYPES[qt[k]])
                not in avoid]
        if not keep:
            continue
        k = np.array(keep)
        take = min(len(k), n - got)
        k = k[:take]
        got += take
        yield i[k], j[k], qt[k]


def plan_counts(people, tok_per_bio, share, n_eval, tag=None, ctx_seed=None):
    """ Сколько вопросов нужно, чтобы они заняли долю `share` токенов корпуса.

    С оракульным контекстом вопрос длиннее на два предложения, и `per_q` меряется ЗДЕСЬ, на
    тех же вопросах, что пойдут в пул. Без этого доля вопросов в токенах уехала бы вверх
    ровно на длину контекста, и R3 сравнивалась бы с плотными руками при другом стенде.
    """
    # длина вопроса меряется, а не угадывается: она зависит от длины имён и значений
    probe, _ = sample_pairs(people, 200, seed=99, tag=tag)
    rows = render(people, probe, seed=99, tag=tag, ctx_seed=ctx_seed)
    per_q = np.mean([len((r['q'] + r['a']).split()) for r in rows]) * 1.35  # слов -> токенов
    n_bio = len(people)
    n_q = int(round(share / (1 - share) * n_bio * tok_per_bio / per_q))
    return n_q, n_eval, float(per_q)


def write(data_dir, seed, share=0.25, n_eval=5000, tok_per_bio=72.6, pool=None,
          qa_frac=0.5):
    """ Разделение людей, отложенные пары двух видов и обучающий пул.

    `qa_frac` -- доля людей, о которых обучение задаёт вопросы (QA-подмножество). Отложенные
    пары основной оси берутся **только из остальных**: о них в обучении были одни биографии,
    и факт надо достать и перенести -- это транспорт, ради которого фаза и ставилась.
    Вторая ось (`eval_qa`) -- те же вопросы о QA-людях: она измеряет разрыв между «знаю в
    формате вопроса» и «знаю из биографии» отдельным числом. `qa_frac=1.0` возвращает
    прежний стенд без разделения.

    `pool` -- размер пула обучающих вопросов. Без него пул равен одной эпохе, и каждый вопрос
    повторяется столько раз, сколько эпох: на N=20000 это 3643 раза, и эталон выучивал
    16 522 пары наизусть (100 % на обучающих против 21 % на отложенных, 17.09).
    """
    people, meta = load_people(data_dir)
    tag = first_tokens(people, data_dir)
    n_q, n_eval, per_q = plan_counts(people, tok_per_bio, share, n_eval, tag)
    qa, bio_only = split_people(people, qa_frac, seed)
    np.save(os.path.join(data_dir, 'qa_people.npy'), qa)
    np.save(os.path.join(data_dir, 'bio_only.npy'), bio_only)

    # основная ось: пары из людей, о которых вопросов в обучении не было
    held, _ = sample_pairs(people, n_eval, seed + 1000, tag=tag,
                           allowed=bio_only if len(bio_only) else None)
    _dump_rows(data_dir, 'eval_pairs', render(people, held, seed + 1000, tag))
    avoid = {(min(i, j), max(i, j), t) for i, j, t in held}

    # вторая ось: те же вопросы о QA-людях, вне обучающего пула
    qa_held, _ = sample_pairs(people, min(n_eval, max(2, len(qa) // 2)), seed + 2000,
                              tag=tag, allowed=qa if len(qa) else None)
    _dump_rows(data_dir, 'eval_qa', render(people, qa_held, seed + 2000, tag))
    avoid |= {(min(i, j), max(i, j), t) for i, j, t in qa_held}

    info = {'n_eval': len(held), 'n_eval_qa': len(qa_held), 'share_target': share,
            'n_people': len(people), 'older_answer': 'full_name',
            'tokens_per_question_est': per_q, 'tokens_per_bio': tok_per_bio,
            'types': list(QTYPES), 'seed': seed, 'n_per_epoch': n_q,
            'qa_frac': qa_frac, 'n_qa_people': int(len(qa)),
            'n_bio_only_people': int(len(bio_only))}

    if pool is None:
        train = sample_pairs(people, n_q, seed, taken=avoid, tag=tag,
                             allowed=qa if len(qa) else None)[0]
        _dump_rows(data_dir, 'questions', render(people, train, seed, tag))
        info.update(n_train=len(train), pool=len(train))
    else:
        info.update(_write_pool(data_dir, people, tag, pool, seed, avoid,
                                allowed=qa if len(qa) else None))
        info.update(n_train=pool, pool=pool)

    with open(os.path.join(data_dir, 'compose_meta.json'), 'w') as f:
        json.dump(info, f, indent=1, ensure_ascii=False)
    return info


def _ctx_length_ratio(people, tag, seed, ctx_seed, data_dir, n_probe=2000):
    """ Во сколько раз вопрос с контекстом длиннее того же вопроса без него, в токенах.

    Пары одни и те же для обеих половин, поэтому композиция пробы (какие типы, какой длины
    имена) сокращается и остаётся ровно вклад контекста.
    """
    from data.bios.tokenizer import BPETokenizer, path_in
    tok = BPETokenizer.load(path_in(data_dir))
    probe, _ = sample_pairs(people, n_probe, seed=97, tag=tag)
    plain = render(people, probe, seed, tag)
    withc = render(people, probe, seed, tag, ctx_seed=ctx_seed)
    n_plain = sum(len(tok.encode_chunk(r['q'] + r['a'])) for r in plain)
    n_ctx = sum(len(tok.encode_chunk(r['q'] + r['a'])) for r in withc)
    return n_ctx / n_plain


def write_ctx(data_dir, seed=1, ctx_seed=1, share=0.25, pool=None, tok_per_bio=72.6,
              sets=('eval_pairs', 'eval_qa')):
    """ Стенд руки R3: те же люди, то же разделение, те же пары -- вопросы с контекстом.

    Ничего из Фазы 3 здесь НЕ пересобирается. Разделение людей читается из `qa_people.npy` и
    `bio_only.npy`, отложенные пары -- из `eval_pairs.jsonl` и `eval_qa.jsonl`, то есть R3
    отвечает на буквально те же вопросы, что A, B, C, M, D3 и T6, с приписанными двумя
    предложениями. Пересборка с тем же сидом дала бы «те же» пары только на словах: любая
    правка генератора сдвинула бы их, и сравнение рук перестало бы быть сравнением рук.

    Что проверяется прямо здесь, а не тестом: рендер БЕЗ контекста обязан воспроизвести
    лежащий на диске файл слово в слово. Если не воспроизводит -- генератор разошёлся со
    стендом Фазы 3, и продолжать нельзя.

    Обучающий пул берётся из той же `iter_pool` с тем же сидом и тем же множеством
    отложенных пар, то есть это тот же поток пар, что у Фазы 3, -- отличается рендер.
    Вопросов на эпоху меньше: доля в токенах держится на `share`, а вопрос с контекстом
    длиннее. Это названная разница бюджетов (равная доля токенов, неравное число различных
    вопросов), и обе величины кладутся в мету.
    """
    people, meta = load_people(data_dir)
    tag = first_tokens(people, data_dir)
    for required in ('qa_people.npy', 'bio_only.npy', 'compose_meta.json'):
        path = os.path.join(data_dir, required)
        if not os.path.exists(path):
            raise SystemExit(f"нет {required}: стенд Фазы 3 не собран, собирать его здесь "
                             f"нельзя -- это сменило бы разделение людей")
    qa = np.load(os.path.join(data_dir, 'qa_people.npy'))
    base = json.load(open(os.path.join(data_dir, 'compose_meta.json')))

    avoid, counts = set(), {}
    for name in sets:
        rows = [json.loads(l) for l in open(os.path.join(data_dir, f'{name}.jsonl'))]
        triples = [(r['i'], r['j'], r['type']) for r in rows]
        plain = render(people, triples, seed, tag)
        for a, b in zip(plain, rows):
            if (a['q'], a['a']) != (b['q'], b['a']):
                raise SystemExit(f"{name}: рендер разошёлся со стендом Фазы 3\n"
                                 f"  было: {b['q']}\n  стало: {a['q']}")
        _dump_rows(data_dir, f'{name}_ctx', render(people, triples, seed, tag, ctx_seed))
        avoid |= {(min(r['i'], r['j']), max(r['i'], r['j']), r['type']) for r in rows}
        counts[name] = len(rows)
        if name == 'eval_pairs':
            _dump_rows(data_dir, f'{name}_ctxshuf',
                       shuffled_context(people, rows, seed, ctx_seed))

    # Сколько ТОКЕНОВ вопросов приходится на эпоху у стенда Фазы 3 -- измерено по пулу, а
    # не взято из `share_target`. Оценка длины вопроса в `plan_counts` (слова x 1.35)
    # занижает её примерно на десятую: на N=20000 цель была 25 %, фактическая доля вышла
    # 27.2 %. Держать надо фактическую -- это и есть «стенд не меняется».
    per_q_plain = base['pool_tokens'] / base['pool']
    q_tokens_per_epoch = base['n_per_epoch'] * per_q_plain
    # Отношение длин меряется НА ОДНИХ И ТЕХ ЖЕ парах и настоящим токенизатором: так из него
    # уходит и разброс по парам, и смещение эвристики.
    per_q_ctx = per_q_plain * _ctx_length_ratio(people, tag, seed, ctx_seed, data_dir)
    n_q = int(round(q_tokens_per_epoch / per_q_ctx))
    info = {'ctx_seed': ctx_seed, 'seed': seed, 'share_target': share,
            'n_people': len(people), 'older_answer': 'full_name',
            'tokens_per_question_est': per_q_ctx, 'tokens_per_bio': tok_per_bio,
            'tokens_per_question_plain': per_q_plain,
            'q_tokens_per_epoch_target': q_tokens_per_epoch,
            'types': list(QTYPES), 'n_per_epoch': n_q, 'of_stand': 'compose_meta.json',
            'n_per_epoch_plain': base['n_per_epoch'],
            'qa_frac': base['qa_frac'], 'n_qa_people': base['n_qa_people'],
            'n_bio_only_people': base['n_bio_only_people']}
    info.update({f'{k}_n': v for k, v in counts.items()})

    if pool is None:
        pool = n_q
    info.update(_write_pool(data_dir, people, tag, pool, seed, avoid,
                            allowed=qa if len(qa) else None,
                            name='questions_ctx', ctx_seed=ctx_seed))
    info.update(n_train=pool, pool=pool)
    with open(os.path.join(data_dir, 'questions_ctx_meta.json'), 'w') as f:
        json.dump(info, f, indent=1, ensure_ascii=False)
    return info


def _dump_rows(data_dir, name, rows):
    with open(os.path.join(data_dir, f'{name}.jsonl'), 'w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def _write_pool(data_dir, people, tag, pool, seed, avoid, sample_rows=2000,
                allowed=None, name='questions', ctx_seed=None):
    """ Пул -> `questions_ids.bin` (int32 подряд) + `questions_off.npy` (границы).

    Текстом пул не пишется: 60 млн вопросов в jsonl -- это десятки гигабайт, которые никто
    не прочтёт. Для чтения глазами и для тестов рядом лежит `questions_sample.jsonl` --
    первые `sample_rows` вопросов того же пула. Формат `.bin` тот же, что у остальных
    токен-кэшей стенда, и читается через `np.memmap`.
    """
    from data.bios.tokenizer import BPETokenizer, path_in
    tok = BPETokenizer.load(path_in(data_dir))
    ids_path = os.path.join(data_dir, f'{name}_ids.bin')
    # границы -- в numpy, а не в списке питоновских int: на 60 млн список весит гигабайты
    offs = np.zeros(pool + 1, dtype=np.int64)
    nw = 0
    sample = []
    seen_keys = set()
    dup = 0
    with open(ids_path, 'wb') as fb:
        for ii, jj, qt in iter_pool(people, pool, seed, avoid, tag, allowed=allowed):
            triples = [(int(a), int(b), QTYPES[c]) for a, b, c in zip(ii, jj, qt)]
            rows = render(people, triples, seed, tag, ctx_seed=ctx_seed)
            if len(sample) < sample_rows:
                sample.extend(rows[:sample_rows - len(sample)])
            if len(seen_keys) < 2_000_000:          # оценка повторности на первых 2 млн
                for i, j, t in triples:
                    k = (min(i, j), max(i, j), t)
                    dup += k in seen_keys
                    seen_keys.add(k)
            buf = []
            for r in rows:
                enc = np.array(tok.encode_chunk(r['q'] + r['a']), dtype=np.int32)
                buf.append(enc)
                nw += 1
                offs[nw] = offs[nw - 1] + len(enc)
            np.concatenate(buf).tofile(fb)
    np.save(os.path.join(data_dir, f'{name}_off.npy'), offs[:nw + 1])
    with open(os.path.join(data_dir, f'{name}_sample.jsonl'), 'w') as f:
        for r in sample:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    for stale in (f'{name}_ids.npz', f'{name}.jsonl'):
        path = os.path.join(data_dir, stale)
        if os.path.exists(path):
            os.remove(path)          # иначе загрузчик или оценщик возьмут прежний пул
    return {'pool_tokens': int(offs[nw]),
            'pool_dup_rate': dup / max(len(seen_keys) + dup, 1),
            'pool_dup_measured_on': len(seen_keys) + dup}


def tokenize(data_dir, name='questions'):
    """ Предтокенизация вопросов в один плоский массив с офсетами.

    На лету это стоило бы минуты на старте каждого прогона: вопросов десятки тысяч, а
    BPE кодирует строку за строкой. Формат тот же, что у остальных кэшей стенда: ids
    подряд и границы, чтобы поток мог резать по документам.
    """
    from data.bios.tokenizer import BPETokenizer
    from data.bios.prepare import path_in
    tok = BPETokenizer.load(path_in(data_dir))
    rows = [json.loads(l) for l in open(os.path.join(data_dir, f'{name}.jsonl'))]
    ids, off = [], [0]
    for r in rows:
        ids.append(np.array(tok.encode_chunk(r['q'] + r['a']), dtype=np.int32))
        off.append(off[-1] + len(ids[-1]))
    flat = np.concatenate(ids) if ids else np.zeros(0, dtype=np.int32)
    np.savez(os.path.join(data_dir, f'{name}_ids.npz'), ids=flat,
             off=np.array(off, dtype=np.int64))
    return len(rows), int(flat.size)


def main(argv=None):
    ap = argparse.ArgumentParser(description='вопросы на композицию двух фактов')
    ap.add_argument('--data', required=True)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--share', type=float, default=0.25)
    ap.add_argument('--n-eval', type=int, default=5000)
    ap.add_argument('--qa-frac', type=float, default=0.5,
                    help='доля людей, о которых обучение задаёт вопросы (1.0 -- без разделения)')
    ap.add_argument('--pool', type=int, default=None,
                    help='размер пула обучающих вопросов (без него -- одна эпоха)')
    ap.add_argument('--tokenize', action='store_true',
                    help='закодировать вопросы токенизатором стенда (после prepare.py)')
    ap.add_argument('--ctx', action='store_true',
                    help='стенд руки R3: те же пары с оракульным контекстом (Фаза 3b); '
                         'стенд Фазы 3 при этом не трогается')
    ap.add_argument('--ctx-seed', type=int, default=1,
                    help='сид выбора шаблонов контекста')
    args = ap.parse_args(argv)
    if args.ctx:
        info = write_ctx(args.data, args.seed, args.ctx_seed, args.share, pool=args.pool)
        if args.tokenize:
            for name in ('eval_pairs_ctx', 'eval_qa_ctx', 'eval_pairs_ctxshuf'):
                n, ntok = tokenize(args.data, name)
                info[f'{name}_tokens'] = ntok
                print(f"{name}: {n} вопросов, {ntok} токенов, {ntok / max(n, 1):.1f} на вопрос")
            q_tok = info['n_per_epoch'] * info['pool_tokens'] / info['pool']
            share = q_tok / (q_tok + info['n_people'] * info['tokens_per_bio'])
            info['q_tokens_per_epoch_measured'] = q_tok
            info['share_measured'] = round(share, 4)
            with open(os.path.join(args.data, 'questions_ctx_meta.json'), 'w') as f:
                json.dump(info, f, indent=1, ensure_ascii=False)
            print(f"доля вопросов в токенах: {share:.1%} (цель {info['share_target']:.0%})")
        print(json.dumps(info, ensure_ascii=False, indent=1))
        return 0
    info = write(args.data, args.seed, args.share, args.n_eval, pool=args.pool,
                 qa_frac=args.qa_frac)
    if args.tokenize:
        # пул уже лежит в .bin: кодировать его повторно из текста нечего и незачем
        names = ('eval_pairs', 'eval_qa') if args.pool else ('questions', 'eval_pairs', 'eval_qa')
        for name in names:
            n, ntok = tokenize(args.data, name)
            info[f'{name}_tokens'] = ntok
            print(f"{name}: {n} вопросов, {ntok} токенов, "
                  f"{ntok / max(n, 1):.1f} на вопрос")
        if args.pool:
            info['questions_tokens'] = int(info['pool_tokens']
                                           * info['n_per_epoch'] / info['pool'])
            print(f"пул: {info['pool']} вопросов, {info['pool_tokens']} токенов, "
                  f"{info['pool_tokens'] / info['pool']:.1f} на вопрос; "
                  f"повторов в пуле {info['pool_dup_rate']:.2%}")
            print(f"на эпоху берётся {info['n_per_epoch']} вопросов из пула")
        share = info['questions_tokens'] / (info['questions_tokens']
                                            + info['n_people'] * info['tokens_per_bio'])
        info['share_measured'] = round(share, 4)
        print(f"доля вопросов в токенах: {share:.1%} (цель {info['share_target']:.0%})")
    print(json.dumps(info, ensure_ascii=False, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
