"""
data/phase4/stoprule.py: NaN stops at once; a single spike does not; a sustained rise of the 20-step moving average by > 0.3 nat over
its minimum stops after exactly 50 steps; a rise that comes back before 50 steps does not.
"""

import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.phase4.stoprule import MovingAverageDivergence                # noqa: E402


def run(seq):
    r = MovingAverageDivergence()
    for k, x in enumerate(seq):
        why = r.update(x)
        if why:
            return k, why
    return None, None


def test_nan_and_spike():
    assert run([3.0] * 30 + [math.nan])[0] == 30
    assert run([3.0] * 30 + [9.0] + [3.0] * 200)[0] is None          # a single spike lifts the 20-step mean by 0.3 for < 50 steps


def test_sustained_rise_stops_after_patience():
    seq = [3.0] * 40 + [4.0] * 200
    k, why = run(seq)
    # the moving average exceeds 3.3 once 7 of its 20 values are 4.0: step 40 + 6 = 46; 50 such steps -> stop at step 95
    assert k == 95 and 'moving average' in why


def test_rise_that_returns_does_not_stop():
    assert run([3.0] * 40 + [4.0] * 40 + [3.0] * 200)[0] is None         # ~46 steps above: below the patience
