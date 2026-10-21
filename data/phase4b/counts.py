"""
Phase 4b (the PHASE4B notes (not in this repository) section 1.1; owner 15.10): mentions and the exposure counters of one document.

    mention     an occurrence of a name form (word tuple after the R1 normalization, data/phase4b/facts.norm_words); overlapping
                occurrences -- the longest wins (then the leftmost); the dropped nested ones are counted
    hub         a form leading to more than one person of the export: its mention counts for nobody; N_hub (record) -- per person of
                the hub, the documents with such a mention
    N_ent       documents with a mention of the entity
    N_fact(a)   documents where a mention of the entity and the scored value of a (label or alias) start within `window` tokens of each
                other, either side, in the document
The entity's own article counts 1 for N_ent and for N_fact of every attested attribute (spec) -- the caller passes `own`.
"""

from __future__ import annotations

import bisect
from collections import Counter

import numpy as np

from data.phase4b.facts import norm_words
from data.phase4b.facts import WORD

WINDOW = 128


class Matcher:
    def __init__(self, forms_of, hubs, value_forms):
        """ forms_of {entity: [form tuples]}; hubs {form: [entities]}; value_forms {value: [form tuples]} """
        self.form = {}                                      # tuple -> entity, or ('hub', entities)
        for e, fs in forms_of.items():
            for f in fs:
                if f not in hubs:
                    self.form[f] = e
        for f, es in hubs.items():
            self.form[f] = ('hub', tuple(es))
        self.value = {}
        for v, fs in value_forms.items():
            for f in fs:
                self.value.setdefault(f, []).append(v)
        self.L = max([len(f) for f in self.form] + [len(f) for f in self.value] + [1])
        self.prefix = {f[:k] for t in (self.form, self.value) for f in t for k in range(1, len(f))}

    def find_forms(self, words):
        return find(words, self.form, self.L, self.prefix)

    def find_values(self, words):
        return find(words, self.value, self.L, self.prefix)


class HashedMatcher:
    """ the same matching over sorted numpy arrays of tuple hashes (no per-worker copies of large dicts after fork): forms_of
    {entity: [forms]} of the STAND; others {form: None} -- forms of people outside the stand (they take part in the longest match and count
    for nobody); hubs {form: [entities]}; value_forms {value: [forms]}. Tuple hashes are Python's (consistent inside one process tree). """

    def __init__(self, forms_of, hubs, value_forms, others=(), lmax=8):
        self.ents = sorted(forms_of)
        eid = {e: i for i, e in enumerate(self.ents)}
        self.hub_lists = []
        pay = {}
        for f in others:
            pay.setdefault(f, -1)
        for e, fs in forms_of.items():
            for f in fs:
                if f not in hubs:
                    pay[f] = eid[e]
        for f, es in hubs.items():
            pay[f] = -2 - len(self.hub_lists)
            self.hub_lists.append(tuple(e for e in es if e in eid))
        self.L = min(lmax, max([len(f) for f in pay] + [len(f) for fs in value_forms.values() for f in fs] + [1]))
        self.too_long = sum(1 for f in pay if len(f) > self.L)
        h = np.array([hash(f) for f in pay], dtype=np.int64)
        p = np.array(list(pay.values()), dtype=np.int64)
        o = np.argsort(h, kind='stable')
        self.fh, self.fp = h[o], p[o]
        vh, vv = [], []
        self.values = sorted(value_forms)
        for k, v in enumerate(self.values):
            for f in value_forms[v]:
                vh.append(hash(f))
                vv.append(k)
        o = np.argsort(np.array(vh, dtype=np.int64), kind='stable')
        self.vh, self.vv = np.array(vh, dtype=np.int64)[o], np.array(vv, dtype=np.int64)[o]

    def _cands(self, words):
        ii, nn, hh = [], [], []
        for i in range(len(words)):
            for n in range(1, min(self.L, len(words) - i) + 1):
                ii.append(i)
                nn.append(n)
                hh.append(hash(tuple(words[i:i + n])))
        return np.array(ii, dtype=np.int64), np.array(nn, dtype=np.int64), np.array(hh, dtype=np.int64)

    def find_forms(self, words):
        ii, nn, hh = self._cands(words)
        if not len(hh):
            return []
        at = np.searchsorted(self.fh, hh).clip(0, max(len(self.fh) - 1, 0))
        ok = (len(self.fh) > 0) & (self.fh[at] == hh) if len(self.fh) else np.zeros(len(hh), dtype=bool)
        out = []
        for i, n, p in zip(ii[ok], nn[ok], self.fp[at[ok]]):
            p = int(p)
            out.append((int(i), int(n), None if p == -1 else self.ents[p] if p >= 0 else ('hub', self.hub_lists[-2 - p])))
        return out

    def find_values(self, words):
        ii, nn, hh = self._cands(words)
        if not len(hh) or not len(self.vh):
            return []
        lo = np.searchsorted(self.vh, hh, side='left')
        hi = np.searchsorted(self.vh, hh, side='right')
        out = []
        for k in np.flatnonzero(hi > lo):
            out.append((int(ii[k]), int(nn[k]), [self.values[int(j)] for j in self.vv[lo[k]:hi[k]]]))
        return out


def words_of(text, offsets):
    """ -> normalized words and the token index of each word's first character (offsets: (start, end) per token) """
    starts = [s for s, _ in offsets]
    ws, wt = [], []
    for m in WORD.finditer(text):
        w = norm_words(m.group(0))
        if not w:
            continue
        ws.append(w[0])
        wt.append(max(0, bisect.bisect_right(starts, m.start()) - 1))
    return ws, wt


def find(words, table, L, prefix=None):
    """ all (i, n, payload) with tuple(words[i:i+n]) in table; `prefix` (the proper prefixes of the table's tuples) stops early """
    out = []
    for i in range(len(words)):
        for n in range(1, min(L, len(words) - i) + 1):
            t = tuple(words[i:i + n])
            p = table.get(t)
            if p is not None:
                out.append((i, n, p))
            if prefix is not None and t not in prefix:
                break
    return out


def longest_wins(cands):
    """ non-overlapping selection, longest first (then leftmost) -> (kept, dropped count) """
    taken, kept, dropped = set(), [], 0
    for i, n, p in sorted(cands, key=lambda c: (-c[1], c[0])):
        span = range(i, i + n)
        if any(j in taken for j in span):
            dropped += 1
            continue
        taken.update(span)
        kept.append((i, n, p))
    return sorted(kept), dropped


def doc_counts(words, word_tok, m, scored, own=None, attested_own=(), window=WINDOW, labels=None):
    """ words, word_tok -- words_of(); m -- Matcher; scored {entity: {attr: value}}. -> {'ent': set, 'hub': set, 'fact': set of (e, a),
    'mentions': int, 'hub_mentions': int, 'dropped': int, 'label_mentions': int}; labels {entity: label tuple} -- mentions through the label
    (the rest are through aliases / redirects / the title: the coverage of the alias table, spec 1.4) """
    kept, dropped = longest_wins(m.find_forms(words))
    pos, hub, n_hub, n_lab = {}, set(), 0, 0
    ends = {}                                              # owner 17.10 (д): the token of the last word of every mention
    for i, n, p in kept:
        if p is None:                                      # a form of a person outside the stand: wins the overlap, counts for nobody
            continue
        if isinstance(p, tuple):
            hub.update(p[1])
            n_hub += 1
        else:
            pos.setdefault(p, []).append(word_tok[i])
            ends.setdefault(p, []).append(word_tok[i + n - 1])
            if labels is not None and tuple(words[i:i + n]) == labels.get(p):
                n_lab += 1
    vpos = {}
    if pos:
        for i, _, vs in m.find_values(words):
            for v in vs:
                vpos.setdefault(v, []).append(word_tok[i])
    fact, causal = set(), set()
    for e, ps in pos.items():
        for a, v in scored.get(e, {}).items():
            if v is not None and any(abs(p - q) <= window for p in ps for q in vpos.get(v, ())):
                fact.add((e, a))
            if v is not None and any(0 < q - p <= window for p in ends[e] for q in vpos.get(v, ())):
                causal.add((e, a))                         # the value starts within `window` tokens AFTER the end of a mention
    ent = set(pos)
    if own is not None:                                    # the entity's own article: 1 for N_ent and N_fact of the attested attributes
        ent.add(own)
        fact.update((own, a) for a in attested_own)
        causal.update((own, a) for a in attested_own)      # the own article -- as in N_fact (journal 17.10 17:43)
    return {'ent': ent, 'hub': hub, 'fact': fact, 'fact_causal': causal, 'mentions': sum(len(v) for v in pos.values()), 'hub_mentions': n_hub,
            'dropped': dropped, 'label_mentions': n_lab}


class Counters:
    def __init__(self):
        self.n_ent, self.n_hub, self.n_fact, self.n_fact_causal = Counter(), Counter(), Counter(), Counter()
        self.mentions = self.hub_mentions = self.dropped = self.docs = self.label_mentions = 0

    def add(self, r):
        self.docs += 1
        self.n_ent.update(r['ent'])
        self.n_hub.update(r['hub'])
        self.n_fact.update(r['fact'])
        self.n_fact_causal.update(r.get('fact_causal', ()))
        self.mentions += r['mentions']
        self.hub_mentions += r['hub_mentions']
        self.dropped += r['dropped']
        self.label_mentions += r.get('label_mentions', 0)

    def merge(self, o):
        self.n_ent.update(o.n_ent)
        self.n_hub.update(o.n_hub)
        self.n_fact.update(o.n_fact)
        self.n_fact_causal.update(getattr(o, 'n_fact_causal', Counter()))
        self.mentions += o.mentions
        self.hub_mentions += o.hub_mentions
        self.dropped += o.dropped
        self.label_mentions += o.label_mentions
        self.docs += o.docs


BUCKETS = ((1, 1), (2, 3), (4, 10), (11, 30), (31, 100), (101, None))


def bucket(n):
    for lo, hi in BUCKETS:
        if n >= lo and (hi is None or n <= hi):
            return f'{lo}' if lo == hi else (f'>{lo - 1}' if hi is None else f'{lo}-{hi}')
    return '0'
