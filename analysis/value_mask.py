"""
Phase 5b, arm M-mask-oracle (owner 08.11): the labels of every token of the training stream -- 0 other document, 1 a biography (template, name),
2 an attribute value of the biography's person (the tokens of ' ' + value searched in the document; the generator as an oracle of the markup only;
the same rule as p4_extra_updates.markup) -- written as a uint8 .npy (memmap) for train_p4 --mem_wgrad_oracle. The biographies are split over
worker processes, each writing its own documents into the shared file.

    python analysis/value_mask.py $KNOWBITS_DATA_ROOT/phase4/mix_4a --out $KNOWBITS_DATA_ROOT/phase4/mix_4a/value_mask.npy --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _work(args):
    mix, out, docs, tok_path = args
    from data.bios.generate import ATTRS
    from data.phase4.evaluate import stand_of
    from data.phase4.tokenizer import P4Tokenizer
    stand, tok = stand_of(mix), P4Tokenizer(tok_path)
    d = np.load(os.path.join(mix, 'docs.npz'))
    off, ln, person = d['offset'], d['length'], d['person']
    tr = np.memmap(os.path.join(mix, 'train.bin'), dtype=np.uint16, mode='r')
    lab = np.load(out, mmap_mode='r+')
    cache, n_all = {}, 0
    for j in docs:
        a, b = int(off[j]) + 1, int(off[j] + ln[j])
        doc = np.asarray(tr[a:b], dtype=np.int64)
        lab[a:b] = 1
        k = int(person[j])
        if k not in cache:
            p = stand.people[k]
            cache[k] = [np.asarray(tok.encode(' ' + p.values[at]), dtype=np.int64) for at in ATTRS]
        found = 0
        for v in cache[k]:
            L = len(v)
            if L == 0 or L > len(doc):
                continue
            hit = np.nonzero((np.lib.stride_tricks.sliding_window_view(doc, L) == v).all(1))[0]
            found += len(hit) > 0
            for h in hit:
                lab[a + int(h):a + int(h) + L] = 2
        n_all += found == len(cache[k])
    lab.flush()
    return len(docs), n_all


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('mix')
    ap.add_argument('--out', required=True)
    ap.add_argument('--tokenizer', default='')
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args(argv)
    info = json.load(open(os.path.join(a.mix, 'mix.json')))
    tok_path = a.tokenizer or os.path.join(os.path.dirname(os.path.normpath(a.mix)), info['tokenizer'])
    d = np.load(os.path.join(a.mix, 'docs.npz'))
    n = int(d['offset'][-1] + d['length'][-1])
    assert not os.path.exists(a.out), f'{a.out} exists'
    lab = np.lib.format.open_memmap(a.out, mode='w+', dtype=np.uint8, shape=(n,))
    del lab
    bio = np.nonzero(d['source'] == 1)[0]
    parts = np.array_split(bio, max(1, a.workers * 4))
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(_work, [(a.mix, a.out, p, tok_path) for p in parts]))
    lab = np.load(a.out, mmap_mode='r')
    counts = sum(np.bincount(np.asarray(lab[i:i + (1 << 26)]), minlength=3) for i in range(0, n, 1 << 26))   # in chunks (1B tokens)
    summary = {'tokens': n, 'bios': int(sum(r[0] for r in res)), 'bios_all_values_found': int(sum(r[1] for r in res)),
               'tokens_by_label': dict(zip(('other', 'bio', 'value'), counts.tolist()))}
    json.dump(summary, open(a.out + '.json', 'w'), indent=1)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
