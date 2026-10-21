"""
The BPE: round trips, the concatenation property the loader and the estimator depend on,
and determinism of training.
"""

import pytest

from data.bios.tokenizer import BPETokenizer, pre_tokenize, word_counts

CORPUS = [" Sarah Xu Trellon was born on March 3, 1943.",
          " She works for Marka Systems in Brightonville.",
          " Her major is Photonology and her employer is Marka Systems."]

@pytest.fixture(scope='module')
def tok():
    return BPETokenizer.train(CORPUS * 20, vocab_size=400)

def test_pre_tokenization_keeps_the_space_with_the_following_word():
    assert pre_tokenize(" March 3, 1943.") == [' March', ' 3', ',', ' 1943', '.']
    assert pre_tokenize("Sarah Xu") == ['Sarah', ' Xu']

def test_round_trip(tok):
    for text in CORPUS:
        assert tok.decode(tok.encode(text)) == text

def test_encoding_is_concatenative_at_pre_token_boundaries(tok):
    a, b = " Sarah Xu Trellon was born on", " March 3, 1943"
    assert tok.encode(a + b) == tok.encode(a) + tok.encode(b)
    assert tok.encode(a + b + '.') == tok.encode(a) + tok.encode(b) + tok.encode('.')

def test_chunk_cache_agrees_with_encode(tok):
    chunk = " Marka Systems"
    assert tok.encode_chunk(chunk) == tok.encode(chunk)
    assert tok.encode_chunk(chunk) == tok.encode(chunk)  # second call comes from the cache

def test_vocabulary_layout(tok):
    assert tok.eot_id == 0
    assert tok.vocab_size <= 400
    assert tok.vocab_size == len(set(tok.vocab))

def test_training_is_a_function_of_the_counts_only():
    a = BPETokenizer.train(CORPUS * 20, 400)
    b = BPETokenizer.train(list(reversed(CORPUS)) * 20, 400)
    assert a.merges == b.merges

def test_unseen_words_still_encode(tok):
    text = " Zzyzx Qqoolp"  # nothing like it in the corpus
    assert tok.decode(tok.encode(text)) == text

def test_word_counts():
    counts = word_counts([" a b a"])
    assert counts[' a'] == 2 and counts[' b'] == 1
