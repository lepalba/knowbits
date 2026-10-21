"""
Build one bioS(N) dataset: the people, the truth table, and the BPE trained on the corpus
they generate.  Everything downstream (train.py, eval/knowbits.py) reads this directory.

    python data/bios/prepare.py --N=20000 --seed=1

The directory name encodes what it is -- data/bios/N20000_s1 -- and the seed fixes the
names, the attributes and the employer -> city map, so two machines produce byte-identical
datasets.  Biographies themselves are never written out: they are rendered on the fly
during training (data/bios/loader.py).
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from data.bios.generate import load_people, sample_corpus, write_dataset  # noqa: E402
from data.bios.tokenizer import BPETokenizer, path_in                     # noqa: E402

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='generate a bioS(N) dataset and its tokenizer')
    ap.add_argument('--N', type=int, required=True)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', type=str, default=None)
    ap.add_argument('--vocab_size', type=int, default=8192)
    ap.add_argument('--sample_bios', type=int, default=50000,
                    help='biographies rendered to collect the BPE word counts')
    args = ap.parse_args()

    # on the GPU box env.sh points KNOWBITS_DATA_ROOT at the SSD; in the repo the default
    # is data/bios/, which is what .gitignore excludes
    data_root = os.environ.get('KNOWBITS_DATA_ROOT')
    default = (os.path.join(data_root, 'bios', f"N{args.N}_s{args.seed}") if data_root
               else os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 f"N{args.N}_s{args.seed}"))
    out = args.out or default
    world, people = write_dataset(out, args.N, args.seed)
    texts = sample_corpus(people, args.seed, exposures=8, limit=args.sample_bios)
    tok = BPETokenizer.train(texts, args.vocab_size)
    tok.save(path_in(out))
    lens = np.array([len(tok.encode(t)) + 1 for t in texts[:2000]])  # +1 for the EOT
    print(f"{out}: N={len(people)}, vocab_size={tok.vocab_size} "
          f"(target {args.vocab_size}), biography {lens.mean():.1f} tokens on average "
          f"(p95 {np.percentile(lens, 95):.0f}, max {lens.max()})")
    print(f"one exposure of the dataset is {len(people) * lens.mean() / 1e6:.2f}M tokens")
