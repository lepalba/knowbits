"""
Step 6 (the BIOS_RU notes (not in this repository) 1.1): the Russian side of bioS-RU -- names, values, templates, questions, and the inverse parse.

Templates mirror the generator's structure (data/bios/generate.py): 5 prefixes x 10 frames = 50 per attribute, template index
t = prefix·10 + frame, frames 0..4 open with the person and can start a biography; {S} -- the subject (the full name in the
opening sentence, a pronoun afterwards), {P} -- a possessive pronoun, {O:gen} / {O:dat} -- the full name in the genitive /
dative. Frames 7..9 hold the name in an oblique case: p_obl = 3/10 = 0.3 (spec 1.1). Gendered endings are written {m|f}.
The value is always last, in the nominative (apposition: «в городе Беадбайнпорт»), followed by the period.

Names: the first name by the dictionary (data/bios_ru/data/first_names.json, with its grammatical gender), middle and last names by
the transliteration rule (names_ru.json); the declension of a name word follows the dictionary gender for the first name and
the person's gender for the middle and last names (executor's reading of «род указан в словаре», recorded).
"""

from __future__ import annotations

import json
import os
import re

from data.bios.generate import ATTRS, MONTHS, N_FRAMES, N_OPENING, NAME_SLOT, VALUE_SLOT

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
CASES = ('nom', 'gen', 'dat')

PREFIXES_RU = ('', 'Согласно записи, ', 'Как отмечает реестр, ', 'Задокументировано, что ', 'В архиве указано, что ')

FRAMES_RU = {
    'birth_date': (
        "{S} родил{ся|ась} {v}",
        "{S} появил{ся|ась} на свет {v}",
        "{S} имеет дату рождения {v}",
        "{S} был{|а} рожден{|а} {v}",
        "{S} отмечает день рождения {v}",
        "{P} дата рождения — {v}",
        "{P} день рождения — {v}",
        "Дата рождения {O:gen} — {v}",
        "В записях дата рождения {O:gen} указана как {v}",
        "Реестр приписывает {O:dat} дату рождения {v}",
    ),
    'birth_city': (
        "{S} родил{ся|ась} в городе {v}",
        "{S} провел{|а} первые годы жизни в городе {v}",
        "{S} родом из города {v}",
        "{S} появил{ся|ась} на свет в городе {v}",
        "{S} вырос{|ла} в городе {v}",
        "{P} место рождения — {v}",
        "{P} родной город — {v}",
        "Город рождения {O:gen} — {v}",
        "В записях местом рождения {O:gen} назван {v}",
        "Реестр указывает {O:dat} родной город {v}",
    ),
    'university': (
        "{S} учил{ся|ась} в вузе {v}",
        "{S} получил{|а} образование в вузе {v}",
        "{S} окончил{|а} вуз {v}",
        "{S} получил{|а} диплом в вузе {v}",
        "{S} поступил{|а} в вуз {v}",
        "{P} альма-матер — {v}",
        "{P} диплом выдан вузом {v}",
        "Вуз {O:gen} — {v}",
        "В записях местом учебы {O:gen} значится {v}",
        "Диплом {O:dat} выдал вуз {v}",
    ),
    'major': (
        "{S} сосредоточил{ся|ась} на области {v}",
        "{S} специализировал{ся|ась} по направлению {v}",
        "{S} занимал{ся|ась} направлением {v}",
        "{S} имеет степень по направлению {v}",
        "{S} посвятил{|а} студенческие годы направлению {v}",
        "{P} специальность — {v}",
        "{P} область обучения — {v}",
        "Специализация {O:gen} — {v}",
        "В записях специальностью {O:gen} названа {v}",
        "Реестр приписывает {O:dat} специальность {v}",
    ),
    'employer': (
        "{S} работает в компании {v}",
        "{S} состоит в штате компании {v}",
        "{S} занимает должность в компании {v}",
        "{S} приш{ел|ла} в компанию {v}",
        "{S} получает зарплату в компании {v}",
        "{P} работодатель — {v}",
        "{P} место работы — компания {v}",
        "Работодатель {O:gen} — {v}",
        "В записях местом работы {O:gen} значится {v}",
        "Зарплату {O:dat} платит компания {v}",
    ),
    'work_city': (
        "{S} работает в городе {v}",
        "{S} живет и работает в городе {v}",
        "{S} каждое утро ездит на работу в городе {v}",
        "{S} держит офис в городе {v}",
        "{S} проводит рабочие дни в городе {v}",
        "{P} рабочее место находится в городе {v}",
        "{P} офис — в городе {v}",
        "Рабочий город {O:gen} — {v}",
        "В записях местом работы {O:gen} указан город {v}",
        "Офис {O:gen} находится в городе {v}",
    ),
}

PRONOUNS_RU = {0: {'{S}': 'он', '{P}': 'его'}, 1: {'{S}': 'она', '{P}': 'её'}}
_GEND = re.compile(r'\{([^{}|]*)\|([^{}|]*)\}')

for _a in ATTRS:
    assert len(FRAMES_RU[_a]) == N_FRAMES
    assert all(FRAMES_RU[_a][i].startswith('{S}') for i in range(N_OPENING)), _a
    assert sum('{O:' in f for f in FRAMES_RU[_a]) == 3 and all('{O:' in f for f in FRAMES_RU[_a][7:]), _a


def _load(name):
    d = json.load(open(os.path.join(DATA, name)))
    d.pop('_seed', None)
    return d


FIRST = _load('first_names.json')
NAMES = _load('names_ru.json')
VALUES = _load('values_ru.json')
SUFFIXES = json.load(open(os.path.join(DATA, 'suffixes.json')))
MONTHS_GEN = SUFFIXES['months_genitive']
CONSONANTS = set('бвгджзклмнпрстфхцчшщ')
VALUE_GROUP = {'birth_city': 'city', 'work_city': 'city', 'university': 'university', 'major': 'major',
               'employer': 'employer'}


def decline(word, gender, case):
    if case == 'nom':
        return word
    if gender == 'm' and word[-1:].lower() in CONSONANTS:
        return word + ('а' if case == 'gen' else 'у')
    if gender == 'f' and word[-1:].lower() == 'а':
        return word[:-1] + ('ы' if case == 'gen' else 'е')
    return word


def name_words(person):
    """ [(Russian word, gender for declension)] of first, middle, last """
    g = 'f' if person.gender == 1 else 'm'
    f = FIRST[person.first]
    return [(f['ru'], f['gender']), (NAMES[person.middle], g), (NAMES[person.last], g)]


def name_ru(person, case='nom'):
    return ' '.join(decline(w, g, case) for w, g in name_words(person))


def date_ru(en):
    """ 'September 19, 1951' -> '19 сентября 1951 года' """
    m, d, y = re.match(r'(\w+) (\d+), (\d+)$', en).groups()
    return f"{int(d)} {MONTHS_GEN[MONTHS.index(m)]} {y} года"


def value_ru(person, attr):
    v = person.values[attr]
    return date_ru(v) if attr == 'birth_date' else VALUES[VALUE_GROUP[attr]][v]


def _gendered(text, gender):
    return _GEND.sub(lambda m: m.group(2) if gender == 1 else m.group(1), text)


def sentence_skeleton(attr, tidx, opening, gender):
    """ the parts of one Russian sentence; the name slot is (NAME_SLOT, case), the value slot VALUE_SLOT, then '.'.
    Every part starts at a pre-token boundary (a space), except the final period. """
    pidx, fidx = divmod(tidx, N_FRAMES)
    prefix = PREFIXES_RU[pidx]
    frame = _gendered(FRAMES_RU[attr][fidx], gender)
    assert frame.endswith('{v}')
    body = frame[:-len(' {v}')]
    m = re.search(r'\{S\}|\{P\}|\{O:(gen|dat)\}', body)
    lead, mid = body[:m.start()].strip(), body[m.end():].strip()
    ph = m.group(0)
    if prefix and lead:
        lead = lead[0].lower() + lead[1:]
    head = (prefix + lead).strip()
    parts = []
    if head:
        parts.append(' ' + head)
    if ph.startswith('{O:'):
        parts.append((NAME_SLOT, m.group(1)))
    elif ph == '{S}' and opening:
        parts.append((NAME_SLOT, 'nom'))
    else:
        pron = PRONOUNS_RU[gender][ph]
        parts.append(' ' + (pron if head else pron[:1].upper() + pron[1:]))
    if mid:
        parts.append(' ' + mid)
    parts.append(VALUE_SLOT)
    parts.append('.')
    return parts


def sentence_parts(person, attr, tidx, opening):
    out = []
    for part in sentence_skeleton(attr, tidx, opening, person.gender):
        if isinstance(part, tuple):
            out.append(' ' + name_ru(person, part[1]))
        elif part is VALUE_SLOT:
            out.append(' ' + value_ru(person, attr))
        else:
            out.append(part)
    return out


def bio_parts(person, plan):
    parts = []
    for i, (attr, tidx) in enumerate(plan):
        parts.extend(sentence_parts(person, attr, tidx, opening=(i == 0)))
    return parts


def question_text(qtype, a, b):
    """ Russian versions of the three composition questions (data/bios/compose.py), the same answer format:
    ' A: fact. B: fact. conclusion.' -- the κ estimator parses it unchanged """
    na, nb = name_ru(a), name_ru(b)
    if qtype == 'older':
        ya, yb = int(a.values['birth_date'].rsplit(' ', 1)[1]), int(b.values['birth_date'].rsplit(' ', 1)[1])
        win = na if ya < yb else nb
        return (f"Кто старше, {na}, или {nb}?", f" {na}: {ya}. {nb}: {yb}. {win}.")
    if qtype == 'same_city':
        ca, cb = value_ru(a, 'work_city'), value_ru(b, 'work_city')
        return (f"Работают ли {na} и {nb} в одном городе?",
                f" {na}: {ca}. {nb}: {cb}. {'Да' if ca == cb else 'Нет'}.")
    if qtype == 'same_birth':
        ca, cb = value_ru(a, 'birth_city'), value_ru(b, 'birth_city')
        return (f"Родились ли {na} и {nb} в одном городе?",
                f" {na}: {ca}. {nb}: {cb}. {'Да' if ca == cb else 'Нет'}.")
    raise ValueError(qtype)


# ---------------------------------------------------------------- the inverse (spec 1.1 test)

def name_forms(people):
    """ every Russian surface form of every name: form -> (person index, case); a form shared by two people maps to a list """
    out = {}
    for i, p in enumerate(people):
        for case in CASES:
            out.setdefault(name_ru(p, case), set()).add((i, case))
    return out


def _value_index(people):
    idx = {a: {} for a in ATTRS}
    for p in people:
        for a in ATTRS:
            idx[a][value_ru(p, a)] = p.values[a]
    return idx


_PATTERNS = None


def _patterns():
    """ (attribute, compiled regex) of every Russian sentence skeleton """
    global _PATTERNS
    if _PATTERNS is None:
        out = []
        for a in ATTRS:
            for t in range(len(PREFIXES_RU) * N_FRAMES):
                for g in (0, 1):
                    for opening in (False, True):
                        rx = ''
                        for part in sentence_skeleton(a, t, opening, g):
                            if isinstance(part, tuple):
                                rx += r' (?P<name>.+?)'
                            elif part is VALUE_SLOT:
                                rx += r' (?P<value>.+?)'
                            else:
                                rx += re.escape(part)
                        out.append((a, re.compile(rx)))
        _PATTERNS = out
    return _PATTERNS


def parse_bio(text, people, forms=None, values=None):
    """ a Russian biography -> [(person index, attribute, EN value)], by matching every sentence against every template.
    Raises if a sentence matches no template or the name is ambiguous. """
    forms = forms if forms is not None else name_forms(people)
    values = values if values is not None else _value_index(people)
    sents = [s for s in re.split(r'(?<=\.)(?= |$)', text.strip()) if s.strip()]
    out, who = [], None
    for s in sents:
        s = ' ' + s.strip()
        hit = None
        for a, rx in _patterns():
            m = rx.fullmatch(s)
            if not m:
                continue
            v = values[a].get(m.group('value'))
            if v is None:
                continue
            if m.groupdict().get('name') is not None:
                cand = forms.get(m.group('name'))
                if not cand:
                    continue
                ids = {i for i, _ in cand}
                if len(ids) != 1:
                    raise ValueError(f'ambiguous name {m.group("name")!r}')
                who = ids.pop()
            hit = (a, v)
            break
        if hit is None:
            raise ValueError(f'no template matches {s!r}')
        assert who is not None, 'a biography opens with the name'
        out.append((who, hit[0], hit[1]))
    return out
