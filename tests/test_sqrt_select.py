""" analysis/sqrt_select.py (owner 10.11): the choice of a on the floor stand and the branch, by the rule recorded before the numbers """
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from analysis.sqrt_select import select                                    # noqa: E402

BASE = {'1': 10.6, '2': 28.08, '3': 50.76, '5': 71.28, '10': 84.52, '30': 96.6, '100': 97.8, '300': 98.04}


def k(low, high=(96.6, 97.8, 98.04)):
    return dict(zip(('1', '2', '3', '5', '10'), low)) | dict(zip(('30', '100', '300'), high))


def test_law_confirmed_smaller_a_within_2():
    r = select(BASE, {0.03: k((20, 45, 66, 80, 88)), 0.05: k((22, 47, 70, 83, 90)), 0.08: k((30, 60, 80, 90, 95), (94.0, 97.8, 98.0))})
    assert r['admissible'] == [0.03, 0.05] and r['arms'][0.03]['mean_low'] == 59.8 and r['arms'][0.05]['mean_low'] == 62.4
    assert r['chosen'] == 0.05 and r['a_960'] == 0.05 and r['branch'].startswith('the law')        # 59.8 < 62.4 − 2
    r = select(BASE, {0.03: k((21, 46, 68, 82, 89)), 0.05: k((22, 47, 70, 83, 90)), 0.08: k((30, 60, 80, 90, 95), (94.0, 97.8, 98.0))})
    assert r['chosen'] == 0.03 and r['a_960'] == 0.03                                               # within 2 -> the smaller a


def test_floor_branch_and_no_branch():
    r = select(BASE, {0.03: k((12, 30, 52, 72, 85)), 0.05: k((13, 31, 55, 74, 86)), 0.08: k((14, 33, 58, 76, 87))})
    assert r['a_960'] == 0.05 and r['branch'].startswith('the shift is not')                         # κ(3) < 60 everywhere
    r = select(BASE, {0.03: k((12, 30, 52, 72, 85)), 0.05: k((13, 31, 62, 74, 86)), 0.08: k((14, 33, 70, 76, 87), (95.5, 97.8, 98.0))})
    assert r['chosen'] == 0.05 and r['a_960'] is None and r['branch'].startswith('no branch')        # 60 <= κ(3) < 65 at the chosen
    r = select(BASE, {a: k((20, 45, 70, 80, 88), (95.0, 97.8, 98.0)) for a in (0.03, 0.05, 0.08)})
    assert r['admissible'] == [] and r['chosen'] is None and r['a_960'] is None                      # none admissible
