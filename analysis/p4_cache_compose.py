"""
Arm M-std-cache (owner 29.10): the composition of the online admission against the df admission of 4a, at the end of the run --
the promoted keys (online_state.npz: perm_codes; hubs at the end apart) against the admission table (index_r1.npz: codes), both ways;
the keys of one side missing on the other are split by their FULL df in the 4a index (index_r1_all.npz: every key of the admitted
shapes, df by source) -- below k_min (df_bio < k_bio and df_text < k_text), above df_max (a hub of the full count), or not counted
(not in the index at all); by the key class of 4a (index_r1_all.npz: key_class -- names / values of bioS, other bioS, entity / lower text).

    python analysis/p4_cache_compose.py out/p4_M_std_cache          # -> <run>/cache_compose.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

CLASS_NAMES = ('name_bios', 'value_bios', 'other_bios', 'entity_text', 'lower_text')


def reasons(codes, allz, info):
    """ the full-count reason a key is (not) admitted: {'below_k_min', 'above_df_max', 'admissible', 'not_counted'} and by class """
    i = np.searchsorted(allz['codes'], codes)
    i = np.clip(i, 0, len(allz['codes']) - 1)
    found = allz['codes'][i] == codes
    dt, db = allz['df_text'][i], allz['df_bio'][i]
    nt, nb = info['n_docs_text'], info['n_docs_bio']
    hub = (dt > info['df_max'] * nt) | (db > info['df_max'] * nb)
    low = (db < info['k_bio']) & (dt < info['k_text'])
    out = {'n': int(len(codes)), 'not_counted': int((~found).sum()), 'above_df_max': int((found & hub).sum()),
           'below_k_min': int((found & ~hub & low).sum()), 'admissible': int((found & ~hub & ~low).sum())}
    kc = allz['key_class'][i]
    out['by_class'] = {nm: int((found & (kc == c)).sum()) for c, nm in enumerate(CLASS_NAMES)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    root = os.environ.get('KNOWBITS_DATA_ROOT', 'data')
    cfg = json.load(open(os.path.join(a.run, 'config.json')))
    mix = os.path.join(root, cfg['mix_dir'])
    st = np.load(os.path.join(a.run, 'online_state.npz'))
    adm = np.sort(np.load(os.path.join(mix, cfg.get('mem_index', 'index_r1.npz')))['codes'].astype(np.int64))
    allz = dict(np.load(os.path.join(mix, 'index_r1_all.npz')))
    o = np.argsort(allz['codes'], kind='stable')
    allz = {k: v[o] for k, v in allz.items()}
    info = json.load(open(os.path.join(mix, 'index_r1.json')))
    info.setdefault('k_bio', 2)
    perm = np.sort(st['perm_codes'].astype(np.int64))
    hub = np.sort(st['hub'].astype(np.int64))
    read = np.setdiff1d(perm, hub, assume_unique=True)
    both = np.intersect1d(perm, adm, assume_unique=True)
    p_only = np.setdiff1d(perm, adm, assume_unique=True)
    a_only = np.setdiff1d(adm, perm, assume_unique=True)
    res = {'run': os.path.basename(os.path.normpath(a.run)), 'promoted': int(len(perm)), 'promoted_hub_at_end': int(len(np.intersect1d(perm, hub))),
           'promoted_read': int(len(read)), 'admitted_4a': int(len(adm)), 'both': int(len(both)),
           'promoted_not_in_4a': int(len(p_only)), 'promoted_not_in_4a_share': float(len(p_only) / max(1, len(perm))),
           'admitted_not_promoted': int(len(a_only)), 'admitted_not_promoted_share': float(len(a_only) / max(1, len(adm))),
           'read_not_in_4a_share': float(len(np.setdiff1d(read, adm, assume_unique=True)) / max(1, len(read))),
           'reasons_promoted_not_in_4a': reasons(p_only, allz, info), 'reasons_admitted_not_promoted': reasons(a_only, allz, info),
           'classes_both': reasons(both, allz, info)['by_class'], 'admission': {k: info[k] for k in ('k_text', 'k_bio', 'df_max', 'n_docs_text', 'n_docs_bio')}}
    json.dump(res, open(a.out or os.path.join(a.run, 'cache_compose.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)}, ensure_ascii=False))
    print('promoted not in 4a:', res['reasons_promoted_not_in_4a'])
    print('admitted not promoted:', res['reasons_admitted_not_promoted'])
    return 0


if __name__ == '__main__':
    sys.exit(main())
