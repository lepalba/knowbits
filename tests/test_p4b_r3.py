""" data/phase4b/r3.py: nearest admitted word within the R3 distance, larger df wins, lexicon words untouched by the caller """
from data.phase4b.r3 import Corrector, levenshtein


def test_levenshtein():
    assert levenshtein('kitten', 'sitting') == 3 and levenshtein('abc', 'abc') == 0 and levenshtein('abc', 'abd') == 1


def test_corrector():
    c = Corrector(['smith', 'smyth', 'johnson', 'johnston', 'paris'], [10, 50, 5, 7, 100])
    assert c.correct('smiht') is None                     # a transposition is 2 edits; length 5 allows 1
    assert c.correct('smth') == 'smyth'                   # smith and smyth both at distance 1 -> the larger df
    assert c.correct('jonhston') == 'johnston'            # length 8 allows 2
    assert c.correct('parsi') is None and c.correct('pariss') == 'paris'
    assert c.correct('zzzzzz') is None
