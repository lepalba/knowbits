"""
Step 5 (the INDEX notes (not in this repository) section 5): one result file for the accumulation run, from what the run and its evaluations
left in the run directory, next to the base run:

    new people (bio-only, all of them): recall worst / mean (last full record of bits.jsonl), κ of the new held-out pairs
                                        (compose.json 'eval_pairs')
    old people:                         recall (accum_check.json, base and accumulated, the same code), κ bio-only and
                                        κ QA of the old held-out sets (compose.json 'eval_pairs_old' / 'eval_qa_old'),
                                        against the base run's compose.json ('eval_pairs' / 'eval_qa')
    weights / index:                    accum_check.json (bitwise checks, new keys in old documents)

    python analysis/s5_result.py out/s5_acc_Isum_N80k_s1 out/s4_Isum_N80k_s1 results/s5_acc_Isum_N80k_s1.json
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.p35_result import jload, last_bits     # noqa: E402
from analysis.p3_gate import kappa                   # noqa: E402
from eval.by_passes import write_atomic              # noqa: E402


def k_of(comp, key):
    if not comp or key not in comp:
        return None
    return kappa(comp[key].get('choice_accuracy', comp[key]['accuracy']))


def build(run, base):
    cfg = jload(run, 'config.json') or {}
    bits = last_bits(run)
    comp, comp_base = jload(run, 'compose.json'), jload(base, 'compose.json')
    chk = jload(run, 'accum_check.json') or {}
    acc = bits['acc_by_attr'] if bits else None
    return {
        'run': os.path.basename(os.path.normpath(run)), 'base': os.path.basename(os.path.normpath(base)),
        'git_hash': cfg.get('git_hash'), 'max_iters': cfg.get('max_iters'),
        'params': (cfg.get('budget') or {}).get('params'),
        'new': {'recall': None if acc is None else min(acc.values()),
                'recall_mean': None if acc is None else sum(acc.values()) / len(acc),
                'recall_by_attr': acc, 'n_persons': None if bits is None else bits.get('n_persons'),
                'full': None if bits is None else bool(bits.get('full')),
                'bits_per_person': None if bits is None else bits['bits_per_person'],
                'kappa': k_of(comp, 'eval_pairs')},
        'old': {'recall_base': (chk.get('old_recall_base') or {}).get('recall'),
                'recall_acc': (chk.get('old_recall_acc') or {}).get('recall'),
                'recall_mean_base': (chk.get('old_recall_base') or {}).get('recall_mean'),
                'recall_mean_acc': (chk.get('old_recall_acc') or {}).get('recall_mean'),
                'kappa_base': k_of(comp_base, 'eval_pairs'), 'kappa_acc': k_of(comp, 'eval_pairs_old'),
                'kappa_qa_base': k_of(comp_base, 'eval_qa'), 'kappa_qa_acc': k_of(comp, 'eval_qa_old'),
                'n_pairs': None if not comp or 'eval_pairs_old' not in comp else comp['eval_pairs_old']['n']},
        'weights': chk.get('weights'), 'added_in_old_docs': (chk.get('added_in_old_docs') or {}).get('count'),
    }


def main(run, base, out):
    res = build(run, base)
    write_atomic(out, res)
    f = lambda x: '—' if x is None else f'{100 * x:.2f}'
    n, o, w = res['new'], res['old'], res['weights'] or {}
    old_s = '=' if w.get('old_rows_equal') else f"≠ у {w.get('old_rows_changed')}"
    print(f"{res['run']}: новые — recall {f(n['recall'])} (среднее {f(n['recall_mean'])}), κ {f(n['kappa'])}; "
          f"старые — recall {f(o['recall_base'])} -> {f(o['recall_acc'])}, κ {f(o['kappa_base'])} -> {f(o['kappa_acc'])}, "
          f"κ QA {f(o['kappa_qa_base'])} -> {f(o['kappa_qa_acc'])}; веса прочее {'=' if w.get('rest_equal') else '≠'}, "
          f"старые строки {old_s}; новых ключей в старых док. {res['added_in_old_docs']}")


if __name__ == '__main__':
    main(*sys.argv[1:4])
