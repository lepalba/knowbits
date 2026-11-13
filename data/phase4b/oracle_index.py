"""
Phase 5b, arm M-rec-wiki-oracle (owner 11.11): the ORACLE index of stand 4b -- the built index (mix/index_r1.npz) plus a row for the full
label of every test / QA entity without one; the stand's list of entities is used for the admission -- an oracle, an upper bound (so marked
in the json). The per-entity counts come from analysis/p4b_entity_admission.py --per-entity (the code of the full label, df in the articles
and in the QA documents, the key shape). The alias table of M-std-al is built again on the new codes (data/phase4b/index.alias_remap: the
label row, now admitted, becomes the canonical row of the entity).

    added rows   df_text -- the articles holding the label key, df_bio -- the QA documents (the counts of the per-entity json), occ_text 0
                 (not counted), shape -- as met in the stream (ENTITY / MIXED ...; -1 when never met), key_class 0 (names), oracle_added True

    python data/phase4b/oracle_index.py $D/phase4b --per-entity $KNOWBITS_OUT_ROOT/out/p4b_entity_admission_per_entity.json
    -> mix/index_r1_oracle.npz, mix/index_r1_oracle.json, mix/index_alias_oracle.npz, mix/index_alias_oracle.json
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)


def oracle_arrays(z, per):
    """ z -- the built index (npz-like mapping), per -- {entity: {code, in_index, df_art, df_qa, shape}} -> (dict of arrays, added codes) """
    base = np.asarray(z['codes'], dtype=np.int64)
    rec = {}
    for e, r in per.items():
        c = r['code']
        if c is None or r['in_index']:
            continue
        rec.setdefault(int(c), r)
    cand = np.array(sorted(rec), dtype=np.int64)
    add = cand[~np.isin(cand, base)]
    codes = np.concatenate([base, add])
    order = np.argsort(codes, kind='stable')
    n0 = len(base)

    def col(name, fill_added):
        old = np.asarray(z[name])
        new = np.array([fill_added(int(c)) for c in add.tolist()], dtype=np.int64).astype(old.dtype)
        return np.concatenate([old, new])[order]
    out = {'codes': codes[order],
           'df_text': col('df_text', lambda c: rec[c]['df_art']),
           'df_bio': col('df_bio', lambda c: rec[c]['df_qa']),
           'occ_text': col('occ_text', lambda c: 0),
           'shape': col('shape', lambda c: -1 if rec[c]['shape'] is None else rec[c]['shape']),
           'key_class': col('key_class', lambda c: 0),
           'oracle_added': np.concatenate([np.zeros(n0, dtype=bool), np.ones(len(add), dtype=bool)])[order]}
    assert (np.diff(out['codes']) > 0).all(), 'codes must stay unique and sorted'
    return out, add


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('build')
    ap.add_argument('--per-entity', required=True)
    a = ap.parse_args(argv)
    from data.phase4b import facts, index
    from wordkeys import Lexicon
    mix = os.path.join(a.build, 'mix')
    z = np.load(os.path.join(mix, 'index_r1.npz'))
    per = json.load(open(a.per_entity))['entities']
    arr, add = oracle_arrays(z, per)
    keep = {k: z[k] for k in z.files if k not in arr}                    # kinds, k_text, n_text, n_bio -- as in the built index
    np.savez(os.path.join(mix, 'index_r1_oracle.npz'), **arr, **keep)
    info = json.load(open(os.path.join(mix, 'index_r1.json')))
    added = [r for r in per.values() if r['code'] is not None and not r['in_index']]
    oj = {'oracle': 'an upper bound: the built index + a row for the full label of every test / QA entity without one (the stand list used '
                    'for the admission; owner 11.11, M-rec-wiki-oracle)',
          'base': 'index_r1.npz', 'rows_base': int(len(z['codes'])), 'rows_added': int(len(add)), 'rows': int(len(arr['codes'])),
          'added_entities': len(added), 'added_df_art_ge1': sum(1 for r in added if r['df_art'] > 0),
          'added_df_art_eq1': sum(1 for r in added if r['df_art'] == 1), 'added_df_art0_df_qa_ge1': sum(1 for r in added if r['df_art'] == 0 and r['df_qa'] > 0),
          'base_rule': {k: info.get(k) for k in ('rule', 'm_ent', 'k_ent', 'k_other', 'df_max')}}
    json.dump(oj, open(os.path.join(mix, 'index_r1_oracle.json'), 'w'), indent=1)
    lex = Lexicon.load(os.path.join(mix, 'index_r1_lex.npz'))
    fm = pickle.load(open(os.path.join(a.build, 'forms.pkl'), 'rb'))
    labels = {e: facts.norm_words(lab) for e, lab in fm['labels'].items()}
    remap, st = index.alias_remap(arr['codes'], lex, fm['stand'], fm['hubs'], labels)
    np.savez(os.path.join(mix, 'index_alias_oracle.npz'), remap=remap)
    json.dump(st | {'index': 'index_r1_oracle.npz'}, open(os.path.join(mix, 'index_alias_oracle.json'), 'w'), indent=1)
    print(json.dumps(oj | {'alias': st}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
