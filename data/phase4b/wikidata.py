"""
Phase 4b (the PHASE4B notes (not in this repository) section 1.1): the QLever TSV exports of Wikidata (executables/bash/p4b_fetch.sh) and the enwiki redirect / page
SQL dumps, parsed into plain Python structures. CPU only, streaming.

    people.tsv    ?p ?title ?label     -- humans (P31 = Q5) with an en.wikipedia article; title = the sitelink (article) title
    aliases.tsv   ?p ?alias            -- en aliases of the people
    p569.tsv      ?p ?v                -- date of birth (xsd:dateTime literal; year precision is stored as YYYY-01-01)
    p19/p27/p106  ?p ?v                -- place of birth / citizenship / occupation (entities)
    values.tsv    ?v ?label            -- en labels of the values
    valalias.tsv  ?v ?alias            -- en aliases of the values
QLever writes literals as "text"@en without escaping inner quotes; a row keeps the column order of the header.
"""

from __future__ import annotations

import gzip
import os
import re

ATTRS_4B = ('p569', 'p19', 'p27', 'p106')
ENTITY = 'http://www.wikidata.org/entity/'


def qid(cell):
    """ <http://www.wikidata.org/entity/Q42> -> 'Q42' """
    cell = cell.strip()
    if cell.startswith('<') and cell.endswith('>'):
        cell = cell[1:-1]
    return cell[len(ENTITY):] if cell.startswith(ENTITY) else cell


def literal(cell):
    """ "text"@en -> text; "1952-03-11T00:00:00Z"^^<...> or a bare value -> its text """
    c = cell.strip()
    m = re.match(r'^"(.*)"(@[A-Za-z-]+|\^\^<[^>]*>)?$', c, flags=re.S)
    return m.group(1) if m else c


def rows(path):
    with open(path, encoding='utf-8') as f:
        next(f)                                           # the header
        for line in f:
            line = line.rstrip('\n')
            if line:
                yield line.split('\t')


def year(cell):
    """ the year of a P569 literal, or None (BCE and malformed dates -- None) """
    m = re.match(r'^(\d{4})-\d\d-\d\d', literal(cell))
    return m.group(1) if m else None


def load(raw):
    """ -> dict with people {qid: (title, label)}, aliases {qid: [alias]}, facts {attr: {qid: [value, ...]}} (Wikidata order, duplicates
    dropped; P569 -- years as strings), value_names {qid: [label, alias, ...]} """
    people = {}
    for r in rows(os.path.join(raw, 'people.tsv')):
        q = qid(r[0])
        if q not in people:                               # several sitelink rows are impossible; keep the first label
            people[q] = (literal(r[1]), literal(r[2]) if len(r) > 2 else '')
    aliases = {}
    for r in rows(os.path.join(raw, 'aliases.tsv')):
        aliases.setdefault(qid(r[0]), []).append(literal(r[1]))
    facts = {}
    for a in ATTRS_4B:
        d = {}
        for r in rows(os.path.join(raw, f'{a}.tsv')):
            q = qid(r[0])
            v = year(r[1]) if a == 'p569' else qid(r[1])
            if v is None:
                continue
            lst = d.setdefault(q, [])
            if v not in lst:
                lst.append(v)
        facts[a] = d
    names = {}
    for r in rows(os.path.join(raw, 'values.tsv')):
        names.setdefault(qid(r[0]), []).insert(0, literal(r[1]))
    for r in rows(os.path.join(raw, 'valalias.tsv')):
        names.setdefault(qid(r[0]), []).append(literal(r[1]))
    return {'people': people, 'aliases': aliases, 'facts': facts, 'value_names': names}


_SQL_TUPLE = re.compile(r"\((\d+),(-?\d+),'((?:[^'\\]|\\.)*)'")


def _unescape(s):
    return re.sub(r"\\(.)", r"\1", s)


def sql_tuples(path):
    """ (first int, second int, first string) of every row of an INSERT dump (page: id, namespace, title; redirect: from, namespace,
    title) """
    op = gzip.open if path.endswith('.gz') else open
    with op(path, 'rt', encoding='utf-8', errors='replace') as f:
        for line in f:                                    # all rows on the INSERT line (older dumps) or one row per line after it (current)
            if not line.startswith(('INSERT INTO', '(')):
                continue
            for m in _SQL_TUPLE.finditer(line):
                yield int(m.group(1)), int(m.group(2)), _unescape(m.group(3))


def redirects(page_sql, redirect_sql, titles):
    """ -> {target title: [redirect source titles]} for the article titles in `titles` (namespace 0; titles with spaces, as in the
    HF text and the sitelinks -- the dumps use underscores) """
    want = {t.replace(' ', '_') for t in titles}
    to = {}                                               # redirect page id -> target title
    for pid, ns, t in sql_tuples(redirect_sql):
        if ns == 0 and t in want:
            to[pid] = t.replace('_', ' ')
    out = {}
    for pid, ns, t in sql_tuples(page_sql):
        if ns == 0 and pid in to:
            out.setdefault(to[pid], []).append(t.replace('_', ' '))
    return out
