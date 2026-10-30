"""
analysis/p4b_eval.p27_same (owner 29.10, stand p4b_nq): p27 on the test entities with an unchanged attestation -- attested in both builds,
the same scored value, the same merged bucket of N_fact.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def test_p27_same():
    from analysis import p4b_eval as pe
    pe.MERGE.clear()
    pe.MERGE.update({'4-10': '4+', '11-30': '4+', '31-100': '4+', '>100': '4+'})
    try:
        sc = {'a': {'p27': 'Q1'}, 'b': {'p27': 'Q2'}, 'c': {'p27': 'Q3'}, 'd': {'p27': None}, 'e': {'p27': 'Q5'}, 'f': {'p27': 'Q6'}}
        so = {'a': {'p27': 'Q1'}, 'b': {'p27': 'Q9'}, 'c': {'p27': None}, 'd': {'p27': 'Q4'}, 'e': {'p27': 'Q5'}, 'f': {'p27': 'Q6'}}
        n = {('a', 'p27'): 1, ('e', 'p27'): 5, ('f', 'p27'): 2}
        no = {('a', 'p27'): 1, ('e', 'p27'): 40, ('f', 'p27'): 4}
        # a: same; b: other value; c: not attested in the other; d: not scored here; e: 4-10 vs 31-100 -- both "4+"; f: 2-3 vs 4-10
        assert pe.p27_same(list('abcdef'), sc, n, so, no) == ['a', 'e']
    finally:
        pe.MERGE.clear()


def test_moe_diag_logreg_matches_sklearn():
    """ analysis/p4_moe_diag.logreg (the probe of (е), owner 29.10; the GPU machine has no sklearn): sklearn's L2 logistic regression, C = 1 """
    import numpy as np
    import pytest
    sk = pytest.importorskip('sklearn.linear_model')
    from analysis.p4_moe_diag import logreg
    rng = np.random.default_rng(3)
    X = rng.normal(size=(300, 8))
    y = (X[:, 0] - 0.5 * X[:, 3] + rng.normal(scale=0.8, size=300) > 0).astype(int)
    w, b = logreg(X, y)
    ref = sk.LogisticRegression(C=1.0, tol=1e-10, max_iter=10000).fit(X, y)
    assert np.allclose(w.numpy(), ref.coef_[0], atol=1e-5) and abs(float(b) - ref.intercept_[0]) < 1e-5
