"""
Phase 4b, diagnostic (а) of the owner (17.10): the rows of the full labels of test and QA entities of a memory arm, by the bucket of the person
(max N_fact; 1 / 2-3 / 4+) -- the number of Adam updates of the row in the run (`t` of rows.pt), ‖v‖ mean and median, the share of rows with
the norm within × 1.5 of the init norm (0.02·√d). The row of a label -- the admitted key of the full label (<= 3 words) through the alias
table of the arm (the canonical row it reads); entities without such a row are counted apart.

    python analysis/p4b_row_stats.py out/p4b_M_std_al --build $D/phase4b
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.phase4b.counts import bucket                                            # noqa: E402
from data.phase4b.wikidata import ATTRS_4B                                        # noqa: E402

GROUPS = {'1': '1', '2-3': '2-3', '4-10': '4+', '11-30': '4+', '31-100': '4+', '>100': '4+'}


def summarize(t, norm, init, factor=1.5):
    if len(t) == 0:
        return {'n': 0}
    return {'n': int(len(t)), 'updates_mean': float(t.mean()), 'updates_median': float(np.median(t)), 'updates_le1_share': float((t <= 1).mean()),
            'updates_zero_share': float((t == 0).mean()), 'norm_mean': float(norm.mean()), 'norm_median': float(np.median(norm)),
            'near_init_share': float(((norm >= init / factor) & (norm <= init * factor)).mean())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--build', required=True)
    a = ap.parse_args(argv)
    import torch
    from data.phase4b import facts, index
    from wordkeys import Lexicon
    cfg = json.load(open(os.path.join(a.run, 'config.json')))
    mix = os.path.join(a.build, 'mix')
    codes = np.load(os.path.join(mix, cfg.get('mem_index', 'index_r1.npz')))['codes']
    remap = np.load(os.path.join(mix, cfg['mem_alias']))['remap'] if cfg.get('mem_alias') else np.arange(len(codes))
    lex = Lexicon.load(os.path.join(mix, 'index_r1_lex.npz'))
    fm = pickle.load(open(os.path.join(a.build, 'forms.pkl'), 'rb'))
    c = pickle.load(open(os.path.join(a.build, 'counts.pkl'), 'rb'))
    sp = json.load(open(os.path.join(a.build, 'split.json')))
    z = torch.load(os.path.join(a.run, 'rows.pt'), map_location='cpu', mmap=True)
    d = z['rows'].shape[1]
    init = 0.02 * d ** 0.5
    words = {e: facts.norm_words(fm['labels'][e]) for e in sp['test'] + sp['qa']}
    full = index.form_codes(list(set(words.values())), lex)
    out = {'run': a.run, 'init_norm': init, 'rows_total': int(len(codes))}
    for part in ('test', 'qa'):
        rows, groups, no_row = [], [], {}
        for e in sp[part]:
            s = fm['scored'][e]
            g = GROUPS[bucket(max(c.n_fact.get((e, x), 0) for x in ATTRS_4B if s[x] is not None))]
            code = full.get(words[e])
            i = int(np.searchsorted(codes, code)) if code is not None else -1
            if code is None or i >= len(codes) or codes[i] != code:
                no_row[g] = no_row.get(g, 0) + 1
                continue
            rows.append(int(remap[i]))
            groups.append(g)
        rows, groups = np.array(rows, dtype=np.int64), np.array(groups)
        order = np.argsort(rows)
        t = z['t'][torch.as_tensor(rows[order])].numpy()
        norm = z['rows'][torch.as_tensor(rows[order])].float().norm(dim=1).numpy()
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        t, norm = t[inv], norm[inv]
        out[part] = {g: summarize(t[groups == g], norm[groups == g], init) | {'no_label_row': no_row.get(g, 0)} for g in ('1', '2-3', '4+')}
        for g, v in out[part].items():
            if v['n']:
                print(f"{part} {g:>4}: строк {v['n']} (без строки {v['no_label_row']}); обновлений средн. {v['updates_mean']:.1f} мед. "
                      f"{v['updates_median']:.0f}, ≤ 1 — {100 * v['updates_le1_share']:.1f} %; ‖v‖ средн. {v['norm_mean']:.3f} мед. "
                      f"{v['norm_median']:.3f} (init {init:.3f}); у init (× 1.5) — {100 * v['near_init_share']:.1f} %", flush=True)
    json.dump(out, open(os.path.join(a.run, 'row_stats.json'), 'w'), indent=1)
    return 0


if __name__ == '__main__':
    sys.exit(main())
