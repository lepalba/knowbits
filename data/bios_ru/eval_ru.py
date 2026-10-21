"""
Step 6 (the BIOS_RU notes (not in this repository) section 4): the per-language evaluation of a bioS-RU checkpoint, with the step-4 estimators UNCHANGED --
eval/compose.evaluate (κ, person choice) with the joint tokenizer, and the phase-0 BitsEvaluator on the language views of the
stand (data/bios_ru/stand.BiosRuData.view).

    κ-within EN   EN people (bio-only pairs), English questions        κ-cross EN→RU   EN people, Russian questions
    κ-within RU   RU people, Russian questions                         κ-cross RU→EN   RU people, English questions
    κ BI en / ru  BI people (within in both languages)
    the same on the held-out QA pairs (κ QA); recall (worst attribute) of EN people in English, RU people in Russian, BI in
    both, and -- for the record -- EN people by the Russian canonical prompt and RU people by the English one.

    python data/bios_ru/eval_ru.py out/s6_RU25_N80k_s1 --data $D/bios/N80000_s1_ru25 [--loop-iters T] [--limit n]

Written atomically to eval_ru.json (one key per checkpoint and T) in the run directory.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from analysis.p3_gate import kappa                                      # noqa: E402
from data.bios_ru.stand import BI, CLASS_NAMES, EN, RU, BiosRuData           # noqa: E402
from eval.accum_check import load_model                                # noqa: E402
from eval.by_passes import write_atomic                                # noqa: E402
from eval.compose import evaluate                                      # noqa: E402

ATTR_OF = {'older': 'birth_date', 'same_city': 'work_city', 'same_birth': 'birth_city'}
KAPPA_CELLS = {('EN', 'en'): 'kappa_within_en', ('RU', 'ru'): 'kappa_within_ru', ('EN', 'ru'): 'kappa_cross_en_ru',
               ('RU', 'en'): 'kappa_cross_ru_en', ('BI', 'en'): 'kappa_bi_en', ('BI', 'ru'): 'kappa_bi_ru'}


def recall(model, view, idx, device, limit=0):
    from eval.knowbits import BitsEvaluator
    idx = [int(i) for i in idx][:limit or None]
    if not idx:
        return None
    rep = BitsEvaluator(view, device=device, population=idx).evaluate(model, indices=idx)
    acc = rep['acc_by_attr']
    return {'n': len(idx), 'recall': min(acc.values()), 'recall_mean': sum(acc.values()) / len(acc), 'acc_by_attr': acc}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--data', required=True)
    ap.add_argument('--ckpt', default='ckpt.pt')
    ap.add_argument('--loop-iters', type=int, default=None)
    ap.add_argument('--limit', type=int, default=0, help='pairs per set and people per group (smoke only)')
    ap.add_argument('--no-recall', action='store_true')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args(argv)
    d = BiosRuData(a.data)
    model, ck = load_model(os.path.join(a.run_dir, a.ckpt), a.device)
    res = {'ckpt': a.ckpt, 'at_iter': ck.get('iter_num'), 'loop_iters': a.loop_iters}
    with torch.no_grad():
        for name in ('eval_pairs', 'eval_qa'):
            for c in CLASS_NAMES:
                for l in ('en', 'ru'):
                    path = os.path.join(a.data, f'{name}_{c}_{l}.jsonl')
                    if not os.path.exists(path):
                        continue
                    rows = [json.loads(x) for x in open(path)][:a.limit or None]
                    rep = evaluate(model, rows, d.tok, a.device, 32, loop_iters=a.loop_iters)
                    k = kappa(rep.get('choice_accuracy', rep['accuracy']))
                    cell = KAPPA_CELLS[(c, l)] + ('' if name == 'eval_pairs' else '_qa')
                    res[cell] = k
                    res[cell + '_detail'] = {'n': rep['n'], 'facts_accuracy': rep['facts_accuracy'],
                                             'accuracy': rep['accuracy'], 'unparsed_rate': rep['unparsed_rate']}
                    # diagnostic (owner, 10.10): κ by attribute -- the question type reads one attribute
                    res[cell + '_by_attr'] = {ATTR_OF[t]: (kappa(b['choice_accuracy']) if b['n'] else None)
                                              for t, b in rep['by_type'].items()}
        if not a.no_recall:
            en, ru = d.view(EN), d.view(RU)
            for c, cname in ((EN, 'EN'), (RU, 'RU'), (BI, 'BI')):
                idx = [i for i in d.bio.tolist() if int(d.lang[i]) == c]
                res[f'recall_{cname}_en'] = recall(model, en, idx, a.device, a.limit)
                res[f'recall_{cname}_ru'] = recall(model, ru, idx, a.device, a.limit)
    out = os.path.join(a.run_dir, 'eval_ru.json')
    stored = json.load(open(out)) if os.path.exists(out) else {}
    stored[a.ckpt + (f'_loop{a.loop_iters}' if a.loop_iters else '')] = res
    write_atomic(out, stored)
    f = lambda x: '—' if x is None else f'{100 * x:.1f}'
    print(f"{os.path.basename(os.path.normpath(a.run_dir))} {a.ckpt}: κ within EN {f(res.get('kappa_within_en'))}, "
          f"RU {f(res.get('kappa_within_ru'))}; cross EN→RU {f(res.get('kappa_cross_en_ru'))}, RU→EN "
          f"{f(res.get('kappa_cross_ru_en'))}; BI en/ru {f(res.get('kappa_bi_en'))} / {f(res.get('kappa_bi_ru'))}")
    if not a.no_recall:
        print('   recall (худший): ' + ', '.join(f"{k[7:]} {f(v['recall'])}" for k, v in res.items()
                                             if k.startswith('recall_') and v))
    return 0


if __name__ == '__main__':
    sys.exit(main())
