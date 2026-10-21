"""
Детектор разлёта: узкое правило, которое обязано ловить разлёт и НЕ ловить нехватку ёмкости.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import diverge                                                        # noqa: E402


def run(losses, mult=diverge.DIVERGE_MULT, iters=diverge.DIVERGE_ITERS, step=10):
    lo, since = float('inf'), None
    for k, x in enumerate(losses):
        lo, since, blew = diverge.update(x, lo, since, k * step, mult, iters)
        if blew:
            return k * step
    return None


def test_the_constants_are_the_named_ones():
    assert diverge.DIVERGE_MULT == 2.0
    assert diverge.DIVERGE_ITERS == 1000


def test_a_blow_up_is_caught_a_thousand_iterations_after_it_starts():
    """ Портрет сида 3 руки A: лосс падает до 0.68, затем уходит к 5.3 и там остаётся. """
    losses = [9.0] + [0.68] * 50 + [5.3] * 300
    at = run(losses)
    assert at is not None
    assert at == (51 + 100) * 10          # ровно 1000 итераций после начала разлёта


def test_a_small_bump_is_not_a_blow_up():
    """ Кратковременный всплеск не гасит прогон: счётчик сбрасывается. """
    losses = [9.0] + [0.68] * 50 + [5.3] * 50 + [0.70] * 200
    assert run(losses) is None


def test_a_run_that_is_merely_bad_is_never_caught():
    """ Рука F проваливает ворота знания по ЁМКОСТИ: лосс высокий с начала и не растёт.
    Детектор обязан её пропустить -- она стоит в сетке как не-iso-бюджет. """
    losses = [9.0] + [3.2] * 500
    assert run(losses) is None
    losses2 = [9.0] + [x for x in (3.2, 3.15, 3.1, 3.05) for _ in range(200)]
    assert run(losses2) is None
