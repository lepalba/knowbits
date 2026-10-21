"""
Phase 4b, diagnostic (г) of the owner (17.10): κ-real@64 of A-std and M-std-al on test and QA entities by strata of the label row of the
memory arm -- no row / row with t <= 3 updates / 4-10 / > 10 (t -- the Adam counter of the canonical row, rows.pt; the row as in
analysis/p4b_row_stats.py) -- inside the buckets of bins.json; per cell (part, bucket, stratum, attribute) up to `--queries` entities
(sample_queries, seed 1), THE SAME for both arms (a paired difference); per-query results are kept (entity, win) for (д). The row swap
of the memory arm -- only on pairs where both X and Y have a label row with t >= 3 (labels of equal word counts), per (attribute, bucket).

    python analysis/p4b_strata.py out/p4b_A_std out/p4b_M_std_al --build $D/phase4b --device cuda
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

from analysis.p4_token_diff import load                                          # noqa: E402
from analysis.p4b_kreal_precheck import logits_fn_of                             # noqa: E402
from data.phase4b import qa                                                       # noqa: E402
from data.phase4b.wikidata import ATTRS_4B                                        # noqa: E402
from eval.kappa_real import kappa_real_k, sample_pairs, sample_queries, value_pool  # noqa: E402

STRATA = ('no_row', 't<=3', 't4-10', 't>10')


def stratum(t):
    return 't<=3' if t <= 3 else 't4-10' if t <= 10 else 't>10'


def label_rows(run_m, build, fm, ents):
    """ {entity: (canonical row, t)} for the entities whose full label is an admitted key of the memory arm """
    import torch
    from data.phase4b import facts, index
    from wordkeys import Lexicon
    cfg = json.load(open(os.path.join(run_m, 'config.json')))
    mix = os.path.join(build, 'mix')
    codes = np.load(os.path.join(mix, cfg.get('mem_index', 'index_r1.npz')))['codes']
    remap = np.load(os.path.join(mix, cfg['mem_alias']))['remap'] if cfg.get('mem_alias') else np.arange(len(codes))
    words = {e: facts.norm_words(fm['labels'][e]) for e in ents}
    full = index.form_codes(list(set(words.values())), Lexicon.load(os.path.join(mix, 'index_r1_lex.npz')))
    rp = os.path.join(run_m, 'rows.pt')
    t = torch.load(rp, map_location='cpu', mmap=True)['t'] if os.path.exists(rp) else torch.zeros(len(codes), dtype=torch.int32)  # param mode (tests)
    out = {}
    for e in ents:
        c = full.get(words[e])
        if c is None:
            continue
        i = int(np.searchsorted(codes, c))
        if i < len(codes) and codes[i] == c:
            r = int(remap[i])
            out[e] = (r, int(t[r]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_a')
    ap.add_argument('run_m')
    ap.add_argument('--build', required=True)
    ap.add_argument('--raw', default=None, help='the raw exports (value labels, all values of X); default <build>/raw')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--queries', type=int, default=1000)
    ap.add_argument('--swap-pairs', type=int, default=1000)
    ap.add_argument('--batch-size', type=int, default=256)
    a = ap.parse_args(argv)
    from analysis import p4b_eval as ev
    from data.phase4.loader import Keys
    from data.phase4.tokenizer import P4Tokenizer
    from data.phase4b.wikidata import load as wd_load
    fm = pickle.load(open(os.path.join(a.build, 'forms.pkl'), 'rb'))
    c = pickle.load(open(os.path.join(a.build, 'counts.pkl'), 'rb'))
    sp = json.load(open(os.path.join(a.build, 'split.json')))
    bins = json.load(open(os.path.join(a.build, 'bins.json')))
    ev.MERGE.update(bins['name'])
    names = wd_load(a.raw or os.path.join(a.build, 'raw'))
    vlab = lambda x, v: v if x == 'p569' else names['value_names'][v][0]                          # noqa: E731
    facts_ = names['facts']
    label = fm['labels']
    tok = P4Tokenizer(os.path.join(a.build, 'tokenizer_16k.json'))
    nf = {(e, x): c.n_fact.get((e, x), 0) for e in label for x in ATTRS_4B}
    rows = label_rows(a.run_m, a.build, fm, sp['test'] + sp['qa'])
    st_of = {e: stratum(rows[e][1]) if e in rows else 'no_row' for e in sp['test'] + sp['qa']}
    pools = {x: value_pool({e: s[x] for e, s in fm['scored'].items()}) for x in ATTRS_4B}
    cells = {}                                       # (part, attr, bucket, stratum) -> queries
    for part in ('test', 'qa'):
        for x in ATTRS_4B:
            for b, es in ev.groups_by_bucket(sp[part], fm['scored'], nf, x).items():
                for s in STRATA:
                    sub = [e for e in es if st_of[e] == s]
                    cells[(part, x, b, s)] = sample_queries(sub, {e: [fm['scored'][e][x]] for e in sub}, a.queries, seed=1)
    out = {'run_a': a.run_a, 'run_m': a.run_m, 'bins': bins['groups'], 'queries': a.queries,
           'strata_sizes': {p: {s: sum(1 for e in sp[p] if st_of[e] == s) for s in STRATA} for p in ('test', 'qa')}, 'cells': {}}
    for arm, run in (('A', a.run_a), ('M', a.run_m)):
        model, cfg, rows_fn = load(run, a.device)
        keys = Keys(os.path.join(a.build, 'mix'), index=cfg.get('mem_index', 'index_r1.npz'), window=cfg.get('mem_window', 0),
                    alias=cfg.get('mem_alias', '')) if rows_fn is not None else None
        f = logits_fn_of(model, keys, rows_fn, a.device)
        for (part, x, b, s), qs in cells.items():
            if not qs:
                continue
            tmpl = {e: qa.EVAL[x][j % 2] for j, e in enumerate(qs)}
            r = kappa_real_k(f, qs, lambda e: [0] + tok.encode(qa.eval_prompt(tmpl[e], label[e])), lambda v: tok.encode(' ' + vlab(x, v)),
                             lambda e: fm['scored'][e][x], lambda e: facts_.get(x, {}).get(e) or [fm['scored'][e][x]], *pools[x], k=64, seed=1,
                             device=a.device, batch_size=a.batch_size, per_query=True)
            out['cells'].setdefault('|'.join((part, x, b, s)), {})[arm] = r
            print(f"{arm} {part} {x} {b} {s}: κ@64 {100 * r['kappa']:.2f} (n {r['n']})", flush=True)
        if rows_fn is not None:
            sw = {}
            for part in ('test', 'qa'):
                for x in ATTRS_4B:
                    for b, es in ev.groups_by_bucket(sp[part], fm['scored'], nf, x).items():
                        ok = sorted(e for e in es if e in rows and rows[e][1] >= 3)
                        pairs = sample_pairs(ok, {e: [fm['scored'][e][x]] for e in ok}, a.swap_pairs * 3, seed=1)
                        r = ev.swap_eval(model, keys, rows_fn, tok, pairs, x, fm['scored'], vlab, label, a.device, a.swap_pairs)
                        sw.setdefault(part, {}).setdefault(x, {})[b] = r | {'eligible': len(ok)}
                        print(f"подмена {part} {x} {b} (t ≥ 3 у обеих): {100 * r['row_share']:.1f} % (n {r['n']}, допущено {len(ok)})", flush=True)
            out['swap_t3'] = sw
        del model
    for part in ('test', 'qa'):
        for b in bins['groups']:
            bn = '+'.join(b)
            for s in STRATA:
                d = [(v['M']['kappa'], v['A']['kappa']) for k, v in out['cells'].items() if k.startswith(f'{part}|') and k.endswith(f'|{bn}|{s}')
                     and v.get('A', {}).get('n') and v.get('M', {}).get('n')]
                if d:
                    m_, a_ = float(np.mean([p for p, _ in d])), float(np.mean([q for _, q in d]))
                    print(f"{part} {bn:>6} {s:>6}: M {100 * m_:.2f}, A {100 * a_:.2f}, Δ {100 * (m_ - a_):+.2f} (атрибутов {len(d)})", flush=True)
    json.dump(out, open(os.path.join(a.run_m, 'strata.json'), 'w'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
