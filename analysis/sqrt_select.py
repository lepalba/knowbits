"""
Phase 5b, the √t schedule on the floor stand (owner 10.11, the rule recorded before the numbers): the choice of a and the branch for the arm
M-lr-sqrt-960, from result.json of the three arms (a = 0.03 / 0.05 / 0.08) and of the base M₀ lowE.

    admissible  κ(E) >= base(E) − 1.0 at E = 30, 100, 300
    choice      among the admissible -- M = the max of the mean κ over E in {1, 2, 3, 5, 10}; the smallest a with its mean >= M − 2.0
    branches    κ(3) < 60 at every a -> "the shift is not the only factor at E < 10": a = 0.05 goes to 960;
                else, a chosen and κ(3) at it >= 65 -> "the law of the shift confirmed": the chosen a goes to 960;
                else -> no branch: nothing goes to 960 (the owner decides)

    python analysis/sqrt_select.py --base out/p4_step0c_M0_lowE --arms out/p4_5b_M0_sqrt_a003 out/p4_5b_M0_sqrt_a005 out/p4_5b_M0_sqrt_a008 --out sqrt_select.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

LOW, HIGH = ('1', '2', '3', '5', '10'), ('30', '100', '300')


def kappa(run):
    b = json.load(open(os.path.join(run, 'result.json')))['by_class']
    return {e: 100.0 * b[e]['kappa'] for e in b}


def select(base, arms):
    """ base -- κ by E (str); arms -- {a: κ by E} -> the decision (dict) """
    rows = {}
    for a, k in sorted(arms.items()):
        rows[a] = {'kappa': {e: round(k[e], 2) for e in LOW + HIGH}, 'mean_low': round(sum(k[e] for e in LOW) / len(LOW), 3),
                   'admissible': all(k[e] >= base[e] - 1.0 for e in HIGH), 'kappa3': round(k['3'], 2)}
    adm = [a for a in rows if rows[a]['admissible']]
    chosen = None
    if adm:
        m = max(rows[a]['mean_low'] for a in adm)
        chosen = min(a for a in adm if rows[a]['mean_low'] >= m - 2.0)
    if all(rows[a]['kappa3'] < 60 for a in rows):
        branch, a960 = 'the shift is not the only factor at E < 10: a = 0.05 to 960 for E = 10-30 only', 0.05
    elif chosen is not None and rows[chosen]['kappa3'] >= 65:
        branch, a960 = 'the law of the shift confirmed: the chosen a to 960', chosen
    else:
        branch, a960 = 'no branch: the owner decides', None
    return {'base': {e: round(base[e], 2) for e in LOW + HIGH}, 'arms': rows, 'admissible': adm, 'chosen': chosen, 'branch': branch, 'a_960': a960}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--arms', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    x = ap.parse_args(argv)
    arms = {json.load(open(os.path.join(r, 'config.json')))['mem_row_lr_sqrt_a']: kappa(r) for r in x.arms}
    res = select(kappa(x.base), arms)
    json.dump(res, open(x.out, 'w'), indent=1)
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
