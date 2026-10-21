"""
A small byte-free BPE for the bioS corpus (ASCII only, so characters are the base
alphabet and no byte-level escaping is needed).

Why our own instead of tiktoken/tokenizers: the corpus is a closed synthetic world of a
few thousand word types, and on d = 128..512 a GPT-2-sized embedding table would dominate
the parameter count that the whole project is measuring bits against.  A ~8K vocabulary
trained on the corpus itself keeps wte small and makes every attribute value a short,
*fixed* token sequence, which is what the bit estimator needs.

Pre-tokenization splits on whitespace/letter/digit/punctuation boundaries, GPT-2 style
(the space belongs to the word that follows it).  That gives the property the loader and
the estimator rely on:

    encode(a + b) == encode(a) + encode(b)   whenever b starts at a pre-token boundary

so template pieces, names and values can be tokenized once and concatenated as int arrays.

Usage:
    python data/bios/tokenizer.py --dir data/bios/N20000_s1 --vocab_size=8192
"""

from __future__ import annotations

import argparse
import heapq
import json
import os
import re
from collections import defaultdict

PATTERN = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")
EOT = '<|endoftext|>'
SPECIALS = (EOT,)
# the closed ASCII alphabet: no unknown characters can appear in a generated corpus
BASE_ALPHABET = tuple(chr(c) for c in range(32, 127))

def pre_tokenize(text):
    return PATTERN.findall(text)

def word_counts(texts):
    counts = defaultdict(int)
    for t in texts:
        for w in pre_tokenize(t):
            counts[w] += 1
    return dict(counts)

def train_bpe(counts, vocab_size, base=BASE_ALPHABET, specials=SPECIALS):
    """ Classic BPE over a word-frequency dictionary, with incremental pair counts (a
    lazy-deletion heap): merges are cheap enough to retrain on every dataset.
    Ties are broken by the pair itself, so the result is a function of `counts` alone. """
    words = list(counts)
    seqs = [list(w) for w in words]
    freq = [counts[w] for w in words]
    pair_count = defaultdict(int)
    pair_words = defaultdict(set)

    def add_pairs(i, sign):
        s = seqs[i]
        for p in zip(s, s[1:]):
            pair_count[p] += sign * freq[i]
            if sign > 0:
                pair_words[p].add(i)

    for i in range(len(seqs)):
        add_pairs(i, +1)
    heap = [(-c, p) for p, c in pair_count.items() if c > 0]
    heapq.heapify(heap)

    merges = []
    budget = vocab_size - len(specials) - len(base)
    while len(merges) < budget and heap:
        negc, pair = heapq.heappop(heap)
        if pair_count.get(pair, 0) != -negc or -negc <= 0:
            continue  # stale entry
        merged = pair[0] + pair[1]
        touched = [i for i in pair_words[pair] if _has_pair(seqs[i], pair)]
        for i in touched:
            add_pairs(i, -1)
            seqs[i] = _merge_seq(seqs[i], pair, merged)
            add_pairs(i, +1)
        merges.append(pair)
        pair_count[pair] = 0
        pair_words.pop(pair, None)
        dirty = set()
        for i in touched:
            for p in zip(seqs[i], seqs[i][1:]):
                dirty.add(p)
        for p in dirty:
            if pair_count.get(p, 0) > 0:
                heapq.heappush(heap, (-pair_count[p], p))
    return merges

def _has_pair(seq, pair):
    return any(seq[i] == pair[0] and seq[i + 1] == pair[1] for i in range(len(seq) - 1))

def _merge_seq(seq, pair, merged):
    out, i = [], 0
    while i < len(seq):
        if i < len(seq) - 1 and seq[i] == pair[0] and seq[i + 1] == pair[1]:
            out.append(merged)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out

class BPETokenizer:
    """ Vocabulary layout: specials first (so eot_id == 0), then the base alphabet in code
    point order, then the merged symbols in merge order.  The layout is a function of the
    merge list, so tokenizer.json only stores the merges. """

    def __init__(self, merges, base=BASE_ALPHABET, specials=SPECIALS):
        self.merges = [tuple(m) for m in merges]
        self.base = tuple(base)
        self.specials = tuple(specials)
        self.vocab = list(self.specials) + list(self.base) + [a + b for a, b in self.merges]
        self.ids = {t: i for i, t in enumerate(self.vocab)}
        self.ranks = {p: r for r, p in enumerate(self.merges)}
        self.eot_id = self.ids[EOT]
        self._word_cache = {}
        self._chunk_cache = {}

    @property
    def vocab_size(self):
        return len(self.vocab)

    def _bpe_word(self, word):
        out = self._word_cache.get(word)
        if out is not None:
            return out
        seq = list(word)
        while len(seq) > 1:
            best, best_rank = None, None
            for i in range(len(seq) - 1):
                r = self.ranks.get((seq[i], seq[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = i, r
            if best is None:
                break
            seq = seq[:best] + [seq[best] + seq[best + 1]] + seq[best + 2:]
        ids = [self.ids[s] for s in seq]
        self._word_cache[word] = ids
        return ids

    def encode(self, text):
        out = []
        for w in pre_tokenize(text):
            out.extend(self._bpe_word(w))
        return out

    def encode_chunk(self, chunk):
        """ encode() with a cache on the whole chunk; only valid for chunks that start at
        a pre-token boundary, which is what data/bios/generate.py produces. """
        ids = self._chunk_cache.get(chunk)
        if ids is None:
            ids = self.encode(chunk)
            self._chunk_cache[chunk] = ids
        return ids

    def decode(self, ids):
        return ''.join(self.vocab[i] for i in ids)

    def save(self, path):
        with open(path, 'w') as f:
            json.dump({'version': 1, 'specials': list(self.specials),
                       'base': list(self.base), 'merges': [list(m) for m in self.merges]},
                      f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        return cls(d['merges'], base=tuple(d['base']), specials=tuple(d['specials']))

    @classmethod
    def train(cls, texts, vocab_size, base=BASE_ALPHABET, specials=SPECIALS):
        return cls(train_bpe(word_counts(texts), vocab_size, base, specials),
                   base=base, specials=specials)

def path_in(data_dir):
    return os.path.join(data_dir, 'tokenizer.json')

if __name__ == '__main__':
    import numpy as np
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from data.bios.generate import load_people, sample_corpus

    ap = argparse.ArgumentParser(description='train the bioS BPE on a generated dataset')
    ap.add_argument('--dir', type=str, required=True)
    ap.add_argument('--vocab_size', type=int, default=8192)
    ap.add_argument('--sample_bios', type=int, default=50000,
                    help='biographies rendered to collect word counts')
    args = ap.parse_args()

    people, meta = load_people(args.dir)
    texts = sample_corpus(people, meta['seed'], exposures=8, limit=args.sample_bios)
    tok = BPETokenizer.train(texts, args.vocab_size)
    tok.save(path_in(args.dir))
    lens = [len(tok.encode(t)) + 1 for t in texts[:2000]]  # +1 for the EOT that ends a bio
    print(f"vocab_size = {tok.vocab_size} (target {args.vocab_size}, "
          f"{len(tok.merges)} merges) -> {path_in(args.dir)}")
    print(f"biography length in tokens: mean {np.mean(lens):.1f}, "
          f"p95 {np.percentile(lens, 95):.0f}, max {max(lens)}")
