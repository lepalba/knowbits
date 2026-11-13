"""
Phase 5b (owner 12.11): analysis/p4b_eval.py with the memory's contribution scaled at evaluation -- model.memory.eval_scale = s (memory.py,
evaluation only: the sum of rows e times s before the gate and W_o; W_o has no bias, so s = 0 -- the rows do not reach the residual, the
weights as they are; the same flag as the probe «gate off» of phase 5a, analysis/val_gate_off.py). A wrapper: p4b_eval.load is replaced for
the call by the load + the flag; the evaluator (eval/kappa_real.py, data/phase4/evaluate.py) and p4b_eval.py are not changed. With s = 1 the
aggregates are byte for byte those of p4b_eval.py (test). Every other argument -- as p4b_eval.py; the output name -- by --suffix.

    python analysis/p4b_eval_gate_off.py out/<arm> --eval-scale 0 --build $D/phase4b --device cuda --records --per-query --suffix _gateoff
"""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    scale = 0.0
    if '--eval-scale' in argv:
        i = argv.index('--eval-scale')
        scale = float(argv[i + 1])
        del argv[i:i + 2]
    from analysis import p4b_eval as pe
    orig = pe.load

    def load(run, device):
        model, cfg, rows_fn = orig(run, device)
        assert getattr(model, 'memory', None) is not None, 'the gate off: an arm with memory only'
        model.memory.eval_scale = scale
        print(f'memory.eval_scale = {scale}', flush=True)
        return model, cfg, rows_fn
    saved = sys.argv
    try:
        pe.load = load
        sys.argv = [os.path.join(ROOT, 'analysis', 'p4b_eval.py')] + argv
        return pe.main()
    finally:
        pe.load, sys.argv = orig, saved


if __name__ == '__main__':
    sys.exit(main())
