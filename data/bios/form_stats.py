"""
Step 4 (owner's refinement of the form rule, 08.10): per token type, over the same training stream as df (epochs 0..E-1,
seed, key 1000) -- occurrences, occurrences opening a document or a sentence, and (piece, word head) pairs of word
continuations (textindex.form_counts). Written to <stand>/form_s<seed>.npz; the classes come from textindex.form_classes.

    python data/bios/form_stats.py $KNOWBITS_DATA_ROOT/bios/N80000_s1 --seed 1 --epochs 3608 --workers 10
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from data.bios.loader import BiosData                 # noqa: E402
from textindex import form_counts, merge_counts       # noqa: E402

_G = {}


def _chunk(epochs):
    d, seed, key = _G['data'], _G['seed'], _G['key']
    V = d.vocab_size
    tot, start, parts = np.zeros(V, np.int64), np.zeros(V, np.int64), []
    for e in epochs:
        toks = d.epoch_tokens(np.random.default_rng([seed, key + e]), e)
        t, s, pc, pn = form_counts(toks, d.tok.vocab, d.eot)
        tot += t
        start += s
        parts.append((pc, pn))
    return tot, start, merge_counts(parts)


def collect(data, seed, epochs, workers=1, key=1000):
    _G.update(data=data, seed=seed, key=key)
    jobs = [list(range(s, min(s + 8, epochs))) for s in range(0, epochs, 8)]
    V = data.vocab_size
    tot, start, parts = np.zeros(V, np.int64), np.zeros(V, np.int64), []
    it = mp.get_context('fork').Pool(workers).imap_unordered(_chunk, jobs) if workers > 1 else map(_chunk, jobs)
    for t, s, p in it:
        tot += t
        start += s
        parts.append(p)
        if len(parts) >= 16:
            parts = [merge_counts(parts)]
    pc, pn = merge_counts(parts)
    return tot, start, pc, pn


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('stand')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--epochs', type=int, required=True)
    ap.add_argument('--workers', type=int, default=1)
    a = ap.parse_args(argv)
    t0 = time.time()
    data = BiosData(a.stand)
    tot, start, pc, pn = collect(data, a.seed, a.epochs, a.workers)
    path = os.path.join(a.stand, f'form_s{a.seed}.npz')
    np.savez(path, tot=tot, start=start, pair_codes=pc, pair_counts=pn, epochs=a.epochs, seed=a.seed)
    print(f"{path}: {int(tot.sum()):,} токенов, {int(start.sum()):,} в начале документа/предложения; "
          f"{len(pc):,} пар (кусок, голова) [{time.time() - t0:.0f} с]")
    return 0


if __name__ == '__main__':
    sys.exit(main())
