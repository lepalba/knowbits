"""
Phase 4b, the evaluation of an arm (the PHASE4B notes (not in this repository) sections 3-4): κ-real by bucket of N_fact (main) and of N_ent (record), by attribute,
on test and QA entities; the row swap (memory arms); records by name form (alias, surname) and the cloze form. val (Wikipedia) and PopQA
come from train_p4 (eval_bios False); FineWeb-Edu val -- `--fineweb` (record).

    pairs      per (attribute, bucket): up to 5 000 pairs (X, Y) of the bucket's entities with different values (eval/kappa_real.sample_pairs,
               seed 1); the bucket of a pair -- N_fact (or N_ent) of (X, attribute)
    query      "Q: {evaluation template}\nA:" with X's label; the two evaluation templates alternate over the pairs (pair k -- template k % 2);
               the value -- ' ' + the label of the scored value (P569 -- the year); verdict by the summed log-probability, per token -- a record
    forms      (record) the same pairs with X's name as an unambiguous alias (if X has one) / as the last word of the label
    cloze      (record) "{X} was born in" style prompts (CLOZE)
    p27-same   (owner 29.10, stand p4b_nq) `--p27-same OTHER_BUILD`: the citizenship only, on the test entities whose p27 is attested in both
               builds with the same scored value and the same (merged) bucket of N_fact -- the question and the cloze forms, as above
               -> p4b_eval_p27same.json (the main evaluation is not run)
    swap       memory arms: X's label rows (slot by slot, as phase 4a; with the alias table every unambiguous form of X reads the canonical
               row, so the label's rows are all of X's rows) replaced by Y's; the share of pairs where log P(v_Y | q_X) > log P(v_X | q_X),
               by bucket; `--swap-pairs` pairs per (attribute, bucket), labels of equal word counts

    measures   (owner 16.10) in every table, beside the pairwise κ-real (now a record): κ-real@64 -- `--queries` entities per (attribute, bucket)
               (sample_queries, seed 1), the scored value against 63 distractors drawn by frequency over the scored values of all attested
               entities, every Wikidata value of X excluded, chance-corrected; the greedy extraction (eval/greedy.py) on the same queries and
               prompts -- a hit if the label or an alias of ANY value of X is in the normalized answer. Query k uses template k % 2.

    python analysis/p4b_eval.py out/p4b_M_std_al --build $D/phase4b --device cuda
    per query (owner 11.11): --per-query [--suffix _pq] -> also p4b_eval<suffix>_per_query.json (the aggregates unchanged)
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from analysis.p4_token_diff import load                                          # noqa: E402
from analysis.p4b_kreal_precheck import logits_fn_of                             # noqa: E402
from data.phase4b import qa                                                       # noqa: E402
from data.phase4b.counts import BUCKETS, bucket                                   # noqa: E402
from data.phase4b.wikidata import ATTRS_4B                                        # noqa: E402
from eval import greedy                                                            # noqa: E402
from eval.kappa_real import kappa_real, kappa_real_k, sample_pairs, sample_queries, value_pool   # noqa: E402

CLOZE = {'p569': '{x} was born in the year', 'p19': '{x} was born in', 'p27': '{x} was a citizen of', 'p106': '{x} worked as a'}
BUCKET_NAMES = [bucket(lo) for lo, _ in BUCKETS]


MERGE = {}                      # bucket -> merged bucket (<build>/bins.json, analysis/p4b_launch_check.py: the spec's merge of short tails)


def groups_by_bucket(entities, scored, n_of, attr):
    """ {bucket: entities} -- the entities with a scored value of attr, grouped by the (merged) bucket of n_of[(e, attr)] (or n_of[e]) """
    groups = {}
    for e in entities:
        v = scored.get(e, {}).get(attr)
        if v is None:
            continue
        n = n_of.get((e, attr), n_of.get(e, 0)) if isinstance(n_of, dict) else 0
        b = bucket(n)
        groups.setdefault(MERGE.get(b, b), []).append(e)
    return groups


def p27_same(entities, scored, n_of, scored_other, n_of_other):
    """ the entities whose p27 is attested in both builds with the same scored value and the same (merged) bucket of N_fact """
    def b(n):
        return MERGE.get(bucket(n), bucket(n))
    return [e for e in entities if scored.get(e, {}).get('p27') is not None and scored_other.get(e, {}).get('p27') == scored[e]['p27']
            and b(n_of.get((e, 'p27'), 0)) == b(n_of_other.get((e, 'p27'), 0))]


def pairs_by_bucket(entities, scored, n_of, attr, n_pairs, seed=1):
    """ {bucket: pairs} of groups_by_bucket """
    groups = groups_by_bucket(entities, scored, n_of, attr)
    vals = {e: [scored[e][attr]] for es in groups.values() for e in es}
    return {b: sample_pairs(sorted(es), vals, n_pairs, seed) for b, es in groups.items()}


def evaluate_sets(f, tok, ents, scored, n_of, value_label, name_of, n_pairs, device, batch_size, cloze=False, n_queries=0, k=64,
                  all_values=None, answers=None, pools=None, per_query=None, tag=''):
    """ per (attribute, bucket): the pairwise κ-real (record) and, with n_queries, κ-real@k ('k64') and the greedy extraction ('greedy');
    all_values(a, e) -> every value of e (excluded from the distractors); answers(a, e) -> labels and aliases of every value of e;
    pools {a: (pool, freq)}; per_query -- a list (owner 11.11): the outcome of every κ-real@k query is appended to it
    ({set, entity, attribute, bucket, win, cands}); the aggregates are the same as without it """
    out = {}
    for a in ATTRS_4B:
        groups = groups_by_bucket(ents, scored, n_of, a)
        vals = {e: [scored[e][a]] for es in groups.values() for e in es}
        for b, es in sorted(groups.items()):
            pairs = sample_pairs(sorted(es), vals, n_pairs, 1) if n_pairs else []
            qs = sample_queries(es, vals, n_queries, seed=1) if n_queries else []
            if not pairs and not qs:
                continue
            tmpl = {x: qa.EVAL[a][j % 2] for j, (x, _) in enumerate(pairs)}
            tmpl_q = {x: qa.EVAL[a][j % 2] for j, x in enumerate(qs)}

            def prompt_with(t):
                def prompt(x):
                    nm = name_of(x)
                    return [0] + tok.encode(CLOZE[a].format(x=nm) if cloze else qa.eval_prompt(t[x], nm))
                return prompt
            r = kappa_real(f, pairs, prompt_with(tmpl), lambda e: tok.encode(' ' + value_label(a, scored[e][a])), device, batch_size) \
                if pairs else {}
            if qs:
                pool, freq = pools[a]
                kr = kappa_real_k(f, qs, prompt_with(tmpl_q), lambda v: tok.encode(' ' + value_label(a, v)), lambda e: scored[e][a],
                                  lambda e: all_values(a, e), pool, freq, k=k, seed=1, device=device, batch_size=batch_size,
                                  per_query=per_query is not None)
                if per_query is not None:
                    qq, ww, cc = kr.pop('queries'), kr.pop('wins'), kr.pop('cands')
                    per_query.extend({'set': tag, 'entity': x, 'attribute': a, 'bucket': b, 'win': w, 'cands': n} for x, w, n in zip(qq, ww, cc))
                r = r | {'k64': kr,
                         'greedy': greedy.extract(f, tok, qs, prompt_with(tmpl_q), lambda e: answers(a, e), batch_size=batch_size)}
            out.setdefault(a, {})[b] = r
    return out


@torch.no_grad()
def swap_eval(model, keys, rows_fn, tok, pairs, attr, scored, value_label, label, device, limit=1000):
    """ memory arms: X's label rows (slot by slot, data/phase4/evaluate.name_slots on X's and Y's labels; with the alias table -- the
    canonical rows) replaced by Y's while the model reads "Q: {template 0}\nA:" about X; -> share of pairs where the value of Y is more
    likely than X's (a tie -- one half), pairs used, pairs skipped (labels of different word counts) """
    from data.phase4.evaluate import name_slots
    from data.phase4.loader import localize
    follow = tok.encode(' was')
    ac = 'cuda' if str(device).startswith('cuda') else 'cpu'
    wins, used, skipped = [], 0, 0
    for x, y in pairs:
        if used >= limit:
            break
        if len(label[x].split()) != len(label[y].split()):
            skipped += 1
            continue
        sx = name_slots(keys, tok, tok.encode(' ' + label[x]), follow)
        sy = name_slots(keys, tok, tok.encode(' ' + label[y]), follow)
        m = {sx[k]: sy[k] for k in sx if k in sy and sx[k] != sy[k]}
        prompt = [0] + tok.encode(qa.eval_prompt(qa.EVAL[attr][0], label[x]))
        vx = tok.encode(' ' + value_label(attr, scored[x][attr]))
        vy = tok.encode(' ' + value_label(attr, scored[y][attr]))
        T = len(prompt) + max(len(vx), len(vy))
        xb = torch.zeros(2, T, dtype=torch.long)
        xb[0, :len(prompt) + len(vx)] = torch.tensor(prompt + vx)
        xb[1, :len(prompt) + len(vy)] = torch.tensor(prompt + vy)
        ev_row, ev_pos, ev_end = keys.events(xb)
        if m:
            src, dst = torch.tensor(list(m)), torch.tensor(list(m.values()))
            hit = ev_row[..., None] == src
            ev_row = torch.where(hit.any(-1), dst[hit.to(torch.uint8).argmax(-1)], ev_row)
        u, loc = localize(ev_row)
        model.memory.ext = (loc.to(device), ev_pos.to(device), rows_fn(u), None if ev_end is None else ev_end.to(device))
        try:
            with torch.autocast(ac, dtype=torch.bfloat16):
                logits, _ = model(xb.to(device), xb.to(device))
        finally:
            model.memory.ext = None
        lp = torch.log_softmax(logits.float(), -1).cpu()
        p = len(prompt)
        sc = [float(lp[r, torch.arange(p - 1, p - 1 + len(v)), torch.tensor(v)].sum()) for r, v in ((0, vx), (1, vy))]
        wins.append(1.0 if sc[1] > sc[0] else 0.5 if sc[1] == sc[0] else 0.0)
        used += 1
    return {'row_share': float(np.mean(wins)) if wins else float('nan'), 'n': used, 'skipped': skipped}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--build', required=True)
    ap.add_argument('--raw', default=None, help='the raw exports (value labels); default <build>/raw')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--pairs', type=int, default=5000)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--records', action='store_true', help='also the form and cloze records')
    ap.add_argument('--swap-pairs', type=int, default=1000, help='pairs per (attribute, bucket) for the row swap (memory arms)')
    ap.add_argument('--queries', type=int, default=1000, help='κ-real@k and greedy: queries per (attribute, bucket) (owner 16.10)')
    ap.add_argument('--k', type=int, default=64)
    ap.add_argument('--p27-same', default=None, help='the other build (4b <-> p4b_nq): p27 on the test entities with an unchanged attestation '
                                                       '-> p4b_eval_p27same.json, nothing else')
    ap.add_argument('--swap-part', default=None, choices=('test', 'qa'),
                    help='only the row swap on this part (owner 17.10: QA entities) -> p4b_swap_<part>.json')
    ap.add_argument('--per-query', action='store_true', help='owner 11.11: also the outcome of every κ-real@k query -> '
                                                              'p4b_eval<suffix>_per_query.json; the aggregates unchanged')
    ap.add_argument('--suffix', default='', help='the output name: p4b_eval<suffix>.json (the re-evaluation of the 4b bases: _pq)')
    a = ap.parse_args()
    from data.phase4.loader import Keys
    from data.phase4.tokenizer import P4Tokenizer
    from data.phase4b.wikidata import load as wd_load
    model, cfg, rows_fn = load(a.run, a.device)
    mix = os.path.join(a.build, 'mix')
    tok = P4Tokenizer(os.path.join(a.build, 'tokenizer_16k.json'))
    keys = Keys(mix, index=cfg.get('mem_index', 'index_r1.npz'), window=cfg.get('mem_window', 0), alias=cfg.get('mem_alias', '')) \
        if rows_fn is not None else None
    f = logits_fn_of(model, keys, rows_fn, a.device)
    fm = pickle.load(open(os.path.join(a.build, 'forms.pkl'), 'rb'))
    c = pickle.load(open(os.path.join(a.build, 'counts.pkl'), 'rb'))
    sp = json.load(open(os.path.join(a.build, 'split.json')))
    out = {'run': a.run, 'build': a.build}
    ap_raw = a.raw or os.path.join(a.build, 'raw')
    names = wd_load(ap_raw) if os.path.isdir(ap_raw) else None
    vlab = (lambda x, v: v if x == 'p569' else names['value_names'][v][0]) if names else (lambda x, v: v)
    label = fm['labels']
    bins = os.path.join(a.build, 'bins.json')
    if os.path.exists(bins):
        MERGE.update(json.load(open(bins))['name'])
        out['bins'] = json.load(open(bins))['groups']
    nf = {(e, x): c.n_fact.get((e, x), 0) for e in label for x in ATTRS_4B}
    ne = {e: c.n_ent.get(e, 0) for e in label}
    if a.swap_part:
        sw = {}
        for x in ATTRS_4B:
            for b, pairs in sorted(pairs_by_bucket(sp[a.swap_part], fm['scored'], nf, x, a.pairs).items()):
                sw.setdefault(x, {})[b] = swap_eval(model, keys, rows_fn, tok, pairs, x, fm['scored'], vlab, label, a.device, a.swap_pairs)
                print(f"подмена {a.swap_part} {x} {b}: {100 * sw[x][b]['row_share']:.1f} % (n {sw[x][b]['n']}, пропущено {sw[x][b]['skipped']})",
                      flush=True)
        json.dump(out | {'swap': sw, 'part': a.swap_part}, open(os.path.join(a.run, f'p4b_swap_{a.swap_part}.json'), 'w'), indent=1)
        return
    facts = names['facts'] if names else {}

    def all_values(x, e):
        return facts.get(x, {}).get(e) or [fm['scored'][e][x]]

    def answers(x, e):
        if x == 'p569' or not names:
            return [vlab(x, v) for v in all_values(x, e)]
        return [n for v in all_values(x, e) for n in names['value_names'].get(v, [v])]
    pools = {x: value_pool({e: s[x] for e, s in fm['scored'].items()}) for x in ATTRS_4B}
    out['measures'] = {'k': a.k, 'queries': a.queries, 'pairs': a.pairs, 'pool_sizes': {x: len(pools[x][0]) for x in ATTRS_4B}}
    kw = dict(n_queries=a.queries, k=a.k, all_values=all_values, answers=answers, pools=pools)
    pq = [] if a.per_query else None
    if a.p27_same:
        same = p27_same(sp['test'], fm['scored'], nf, pickle.load(open(os.path.join(a.p27_same, 'forms.pkl'), 'rb'))['scored'],
                        pickle.load(open(os.path.join(a.p27_same, 'counts.pkl'), 'rb')).n_fact)
        sub = {e: {'p27': fm['scored'][e]['p27']} for e in same}
        res = {'n_fact': evaluate_sets(f, tok, same, sub, nf, vlab, label.get, a.pairs, a.device, a.batch_size, **kw),
               'cloze': evaluate_sets(f, tok, same, sub, nf, vlab, label.get, a.pairs, a.device, a.batch_size, cloze=True, **kw)}
        out |= {'p27_same': {'other': a.p27_same, 'entities': len(same), 'test_p27_scored': sum(1 for e in sp['test'] if fm['scored'][e]['p27'] is not None),
                             'by_bucket': {b: len(es) for b, es in groups_by_bucket(same, sub, nf, 'p27').items()}, 'test': res}}
        for fam, r in res.items():
            print(f"p27 неизменная аттестация, {fam}: " + ', '.join(f"{b} {100 * x['k64']['kappa']:.2f} (n {x['k64']['n']})" for b, x in r.get('p27', {}).items() if 'k64' in x), flush=True)
        json.dump(out, open(os.path.join(a.run, 'p4b_eval_p27same.json'), 'w'), indent=1)
        return
    for part in ('test', 'qa'):
        ents = sp[part]
        out[part] = {'n_fact': evaluate_sets(f, tok, ents, fm['scored'], nf, vlab, label.get, a.pairs, a.device, a.batch_size, **kw,
                                             per_query=pq, tag=f'{part}/n_fact')}
        if part == 'test':
            out[part]['n_ent'] = evaluate_sets(f, tok, ents, fm['scored'], ne, vlab, label.get, a.pairs, a.device, a.batch_size, **kw,
                                               per_query=pq, tag=f'{part}/n_ent')
            if a.records:
                hubs = fm['hubs']
                alias = {e: next((' '.join(w) for w in fm['stand'][e] if w not in hubs and ' '.join(w) != label[e].lower()), None)
                         for e in ents}
                with_alias = [e for e in ents if alias[e]]
                out[part]['form_alias'] = evaluate_sets(f, tok, with_alias, fm['scored'], nf, vlab, alias.get, a.pairs, a.device,
                                                        a.batch_size, **kw)
                out[part]['form_surname'] = evaluate_sets(f, tok, ents, fm['scored'], nf, vlab, lambda e: label[e].split()[-1], a.pairs,
                                                          a.device, a.batch_size, **kw)
                out[part]['cloze'] = evaluate_sets(f, tok, ents, fm['scored'], nf, vlab, label.get, a.pairs, a.device, a.batch_size,
                                                   cloze=True, **kw)
    if rows_fn is not None:
        sw = {}
        for x in ATTRS_4B:
            for b, pairs in sorted(pairs_by_bucket(sp['test'], fm['scored'], nf, x, a.pairs).items()):
                sw.setdefault(x, {})[b] = swap_eval(model, keys, rows_fn, tok, pairs, x, fm['scored'], vlab, label, a.device, a.swap_pairs)
        out['test']['swap'] = sw
    for part in ('test', 'qa'):
        for b in sorted({MERGE.get(x, x) for x in BUCKET_NAMES}, key=lambda x: BUCKET_NAMES.index(x.split('+')[0])):
            cell = {x: out[part]['n_fact'][x][b] for x in ATTRS_4B if b in out[part]['n_fact'].get(x, {})}
            if not cell:
                continue
            msg = [f"{part} N_fact {b:>6}:"]
            for key, nm in (('k64', f'κ-real@{a.k}'), ('greedy', 'жадная'), ('kappa', 'κ-real попарно')):
                v = {x: (r[key]['kappa'] if key == 'k64' else r[key]['acc'] if key == 'greedy' else r[key]) for x, r in cell.items() if key in r}
                if v:
                    msg.append(f"{nm} {100 * float(np.mean(list(v.values()))):.2f} (" + ', '.join(f'{x} {100 * y:.1f}' for x, y in v.items()) + ');')
            print(' '.join(msg), flush=True)
    json.dump(out, open(os.path.join(a.run, f'p4b_eval{a.suffix}.json'), 'w'), indent=1)
    if pq is not None:
        json.dump({'run': a.run, 'queries': pq}, open(os.path.join(a.run, f'p4b_eval{a.suffix}_per_query.json'), 'w'))


if __name__ == '__main__':
    main()
