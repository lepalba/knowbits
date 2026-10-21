"""
Phase 4b, section 6 item 2: the tables for the journal BEFORE any GPU run -- attested facts by attribute (P569 weak / strict), bucket sizes
(by person: max N_fact over the attested attributes -- the owner's expectation; by (entity, attribute) -- record and the base of κ-real),
test entities per bucket (>= 2 000 for a verdict; "> 100" merges into "31–100" when short), QA token share, admission and rows,
alias coverage, hubs, mononyms by bucket. Candidates per position -- data/phase4/cand_stats.py on the mix (separately).

    python analysis/p4b_tables.py $D/phase4b
"""

from __future__ import annotations

import json
import os
import pickle
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.phase4b.counts import BUCKETS, bucket                                   # noqa: E402
from data.phase4b.wikidata import ATTRS_4B                                        # noqa: E402

NAMES = [bucket(lo) for lo, _ in BUCKETS]
EXPECT = {'1': (55, 75), '2-3': (12, 22), '4-10': (6, 12), '11-30': (2, 5), '31-100': (0.5, 2), '>100': (0, 0.5)}   # owner 15.10, % of people


def label_rows(build, fm, c, scored, people):
    """ owner 16.10 21:38: per bucket of the person (max N_fact) -- stand entities with / without the row of their full label (<= 3 words,
    words in the lexicon); labels longer than 3 words or with a word outside the lexicon -- 'no_key' """
    import numpy as np
    from data.phase4b import facts, index
    from wordkeys import Lexicon
    z = os.path.join(build, 'mix', 'index_r1.npz')
    lx = os.path.join(build, 'mix', 'index_r1_lex.npz')
    if not (os.path.exists(z) and os.path.exists(lx)):
        return None
    adm = np.load(z)['codes']
    words = {e: facts.norm_words(fm['labels'][e]) for e in people}
    full = index.form_codes(list(set(words.values())), Lexicon.load(lx))
    out = {}
    for e in people:
        b = bucket(max(c.n_fact.get((e, a), 0) for a in ATTRS_4B if scored[e][a] is not None))
        cell = out.setdefault(b, {'with_row': 0, 'without_row': 0, 'no_key': 0})
        code = full.get(words[e])
        if code is None:
            cell['no_key'] += 1
        else:
            i = int(np.searchsorted(adm, code))
            cell['with_row' if i < len(adm) and adm[i] == code else 'without_row'] += 1
    return {b: out.get(b, {'with_row': 0, 'without_row': 0, 'no_key': 0}) for b in NAMES}


def main(argv=None):
    build = (argv or sys.argv[1:])[0]
    fm = pickle.load(open(os.path.join(build, 'forms.pkl'), 'rb'))
    c = pickle.load(open(os.path.join(build, 'counts.pkl'), 'rb'))
    sp = json.load(open(os.path.join(build, 'split.json')))
    fi = json.load(open(os.path.join(build, 'forms_info.json')))
    ix = json.load(open(os.path.join(build, 'mix', 'index_r1.json')))
    al = json.load(open(os.path.join(build, 'mix', 'index_alias.json'))) if os.path.exists(os.path.join(build, 'mix', 'index_alias.json')) else {}
    ents = sorted(fm['labels'])
    scored = fm['scored']
    att = fm['attest']
    out = {'entities': len(ents)}
    out['attested'] = {}
    for a in ATTRS_4B:
        has = sum(1 for e in ents if att.get(e, {}).get(a, {}).get('n_values', 0) > 0)
        n = sum(1 for e in ents if scored.get(e, {}).get(a) is not None)
        out['attested'][a] = {'with_wikidata_fact': has, 'attested': n, 'share': n / max(1, has)}
    weak = [e for e in ents if att.get(e, {}).get('p569', {}).get('attested')]
    strict = [e for e in weak if att[e]['p569'].get('strict')]
    out['p569'] = {'weak': len(weak), 'strict': len(strict), 'weak_not_strict_share': 1 - len(strict) / max(1, len(weak))}
    attested_people = [e for e in ents if any(scored.get(e, {}).get(a) is not None for a in ATTRS_4B)]
    summary = Counter(bucket(max(c.n_fact.get((e, a), 0) for a in ATTRS_4B if scored[e][a] is not None)) for e in attested_people)
    n_att = len(attested_people)
    out['by_person'] = {b: {'n': summary.get(b, 0), 'share': 100 * summary.get(b, 0) / max(1, n_att),
                            'expected': EXPECT[b], 'in_range': EXPECT[b][0] <= 100 * summary.get(b, 0) / max(1, n_att) <= EXPECT[b][1]}
                        for b in NAMES}
    out['by_person']['no_attested_fact'] = len(ents) - n_att
    out['bucket1_over_80'] = 100 * summary.get('1', 0) / max(1, n_att) > 80
    test = set(sp['test'])
    out['by_attr'] = {a: {b: {'all': 0, 'test': 0} for b in NAMES} for a in ATTRS_4B}
    for e in ents:
        for a in ATTRS_4B:
            if scored.get(e, {}).get(a) is None:
                continue
            b = bucket(c.n_fact.get((e, a), 0))
            out['by_attr'][a][b]['all'] += 1
            out['by_attr'][a][b]['test'] += e in test
    out['merge_over_100'] = {a: out['by_attr'][a]['>100']['test'] < 2000 for a in ATTRS_4B}
    out['short_buckets'] = {a: [b for b in NAMES if out['by_attr'][a][b]['test'] < 2000] for a in ATTRS_4B}
    mono = [e for e in ents if len(fm['labels'][e].split()) == 1]
    out['mononyms'] = {'n': len(mono), 'by_person_bucket': dict(Counter(
        bucket(max([c.n_fact.get((e, a), 0) for a in ATTRS_4B if scored.get(e, {}).get(a) is not None] or [0])) for e in mono))}
    out['split'] = sp['info']
    out['index'] = {k: ix.get(k) for k in ('n_articles', 'n_qa_docs', 'rule', 'max_rows', 'm_ent', 'k_ent', 'k_other', 'df_max', 'rows', 'tried', 'correction',
                                           'labels_in_articles', 'entity_multi_rows',
                                           'entity_multi_rows_df1', 'by_class', 'labels', 'labels_over_3_words', 'labels_with_full_row')}
    out['index']['entity_multi_df1_share'] = (ix.get('entity_multi_rows_df1', 0) / max(1, ix.get('entity_multi_rows', 0)))
    out['label_row_by_person_bucket'] = label_rows(build, fm, c, scored, attested_people)
    out['alias'] = al
    out['mentions'] = {'unambiguous': c.mentions, 'through_label': c.label_mentions, 'through_alias_share': 1 - c.label_mentions / max(1, c.mentions),
                       'through_hubs': c.hub_mentions, 'nested_dropped': c.dropped, 'docs': c.docs}
    out['forms'] = fi
    json.dump(out, open(os.path.join(build, 'tables.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
