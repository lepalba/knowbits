"""
Phase 4b (the PHASE4B notes (not in this repository) section 1.1; executor's choices 3-6 accepted by the owner 15.10, with the owner's additions): attestation of the
facts by the text of the entity's own article, the scored value of a multi-valued attribute, and the forms of an entity's name with the
hub rule.

Matching is word-level after the R1 normalization (wordkeys.normalize: NFKC, lower case, joiners removed): a value (label or alias) is
attested when its word sequence occurs contiguously in the article's word sequence. Words of a raw text: runs of letters / digits joined by
the R1 joiners (- ' ’ .), as wordkeys reads words off the tokens.

P569 (owner 15.10): weak -- the year occurs in the article as a four-digit number; strict -- in the first 300 characters. The verdict
uses the weak form; the share of weak-but-not-strict is logged.
"""

from __future__ import annotations

import re

import wordkeys as wk

WORD = re.compile(r"[^\W_]+(?:[-'’.][^\W_]+)*", re.UNICODE)
STRICT_CHARS = 300
PAREN = re.compile(r'\s*\([^()]*\)\s*$')


def norm_words(text):
    return tuple(wk.normalize(w) for w in WORD.findall(text))


def contains(hay, needle):
    """ the word tuple `needle` occurs contiguously in `hay` """
    n = len(needle)
    if not n or n > len(hay):
        return False
    first = needle[0]
    for i in range(len(hay) - n + 1):
        if hay[i] == first and hay[i:i + n] == needle:
            return True
    return False


def year_in(text, y, limit=None):
    t = text if limit is None else text[:limit]
    return re.search(rf'(?<!\d){re.escape(y)}(?!\d)', t) is not None


def attest(text, facts, value_names):
    """ text -- the article; facts {attr: [values]} of the entity (p569 -- years); value_names {qid: [label, alias, ...]}.
    -> {attr: {'attested': [values in Wikidata order], 'n_values': values in Wikidata, 'strict': bool (p569 only: the scored year is also
    in the first 300 chars)}} """
    words = norm_words(text)
    at = {}                                               # word -> positions (one pass; a value name is looked up by its first word)
    for i, w in enumerate(words):
        at.setdefault(w, []).append(i)

    def has(name):
        nw = norm_words(name)
        return bool(nw) and any(words[i:i + len(nw)] == nw for i in at.get(nw[0], ()))
    out = {}
    for a, vals in facts.items():
        if a == 'p569':
            ok = [y for y in vals if year_in(text, y)]
            out[a] = {'attested': ok, 'strict': bool(ok) and year_in(text, ok[0], STRICT_CHARS), 'n_values': len(vals)}
        else:
            ok = [v for v in vals if any(has(nm) for nm in value_names.get(v, ()) if nm)]
            out[a] = {'attested': ok, 'n_values': len(vals)}
    return out


def scored(att):
    """ the scored value of an attribute: the first attested in Wikidata order (choice 4), or None """
    return att['attested'][0] if att['attested'] else None


def label_of(title, label):
    """ the label of an entity (owner 16.10): the English label of Wikidata, else the article title without the trailing parenthetical
    (9 695 stand entities had no English label -- empty names in the QA documents and the evaluation prompts) """
    return label.strip() if label and label.strip() else PAREN.sub('', title or '').strip()


def forms(title, label, aliases, redirect_titles, strip_paren=True):
    """ the name forms of an entity (choice 6): the label, the en aliases, the redirect titles, and the article title; a trailing
    parenthetical disambiguation ("John Smith (footballer)") is dropped when `strip_paren`. -> sorted set of normalized word tuples """
    out = set()
    for f in [label, title, *aliases, *redirect_titles]:
        if not f:
            continue
        if strip_paren:
            f = PAREN.sub('', f)
        w = norm_words(f)
        if w:
            out.add(w)
    return sorted(out)


def hub_forms(forms_of):
    """ forms_of {entity: [form tuples]} -> {form: [entities]} for the forms leading to more than one entity (owner 15.10: such a form
    stays an ordinary R1 key -- a hub -- and is not in the alias table of M-std-al) """
    owners = {}
    for e, fs in forms_of.items():
        for f in fs:
            owners.setdefault(f, []).append(e)
    return {f: es for f, es in owners.items() if len(es) > 1}


def alias_table(forms_of):
    """ the oracle alias table of M-std-al: unambiguous form -> its entity (hub forms excluded) """
    hubs = hub_forms(forms_of)
    return {f: e for e, fs in forms_of.items() for f in fs if f not in hubs}
