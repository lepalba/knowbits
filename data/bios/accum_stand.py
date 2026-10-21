"""
Step 5 (the INDEX notes (not in this repository) section 5): the stand of the accumulation -- new people for a trained stand, drawn
by the generator UNCHANGED: the same world (name pools, values, employer -> city; `build_world` with the
old stand's seed) and a NEW seed of the people (`sample_people(world, n, people_seed)`). New people get new
ids 0..n-1 of the new stand; a name triple of the old stand is skipped (the draw is longer by the
collisions and cut at n), so every new full name is new.

All new people are bio-only: the training stream of step 5 is their biographies alone (no question pool
on disk, so `BiosData` serves bios only), the reader is frozen, and recall/κ are measured on them as on
the bio-only people of the old stand. The tokenizer is the old stand's (a copy): the backbone is frozen.

    python data/bios/accum_stand.py $KNOWBITS_DATA_ROOT/bios/N80000_s1 --n 20000 --people-seed 2

Writes <old>_acc<n//1000>k_p<people_seed>/ next to the old stand: persons.jsonl, meta.json (+ the origin),
tokenizer.json, bio_only.npy (all), qa_people.npy (empty), eval_pairs.jsonl (+ _ids.npz) -- held-out pairs
among the new people with the conventions of data/bios/compose.py (seed + 1000), sample.txt.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from data.bios.compose import _dump_rows, first_tokens, render, sample_pairs, tokenize  # noqa: E402
from data.bios.generate import Person, build_world, load_people, meta_dict, sample_corpus, sample_people  # noqa: E402


def new_people(old_people, world, n, people_seed, keep_old_names=False):
    """ n people of `sample_people(world, ·, people_seed)` whose name triple is not in the old stand; ids 0..n-1.
    keep_old_names: the plain draw of n, homonyms of old people included (owner's question of 10.10) """
    old = set() if keep_old_names else {(p.first, p.middle, p.last) for p in old_people}
    extra = 0
    while True:
        drawn = sample_people(world, n + extra, people_seed)
        keep = [p for p in drawn if (p.first, p.middle, p.last) not in old]
        if len(keep) >= n:
            break
        extra = 2 * extra + (n + extra - len(keep))
    out = [Person(pid=k, first=p.first, middle=p.middle, last=p.last, gender=p.gender, values=p.values)
           for k, p in enumerate(keep[:n])]
    return out, len(drawn) - len(keep), n + extra


def write(old_dir, out_dir, n, people_seed, compose_seed=1, n_eval=5000, keep_old_names=False):
    old_people, old_meta = load_people(old_dir)
    world = build_world(old_meta['seed'])
    assert world.first == old_meta['pools']['first'] and world.cities == old_meta['pools']['cities'], \
        'the world of the old stand is not reproduced'
    people, collisions, drawn = new_people(old_people, world, n, people_seed, keep_old_names)
    old_names = {p.name for p in old_people}
    homonyms = sum(p.name in old_names for p in people)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'persons.jsonl'), 'w') as f:
        for p in people:
            f.write(json.dumps({'pid': p.pid, 'first': p.first, 'middle': p.middle, 'last': p.last,
                                'gender': p.gender, 'values': p.values}) + '\n')
    meta = meta_dict(world, people)
    meta['accumulation'] = {'old_stand': os.path.basename(os.path.normpath(old_dir)), 'old_N': len(old_people),
                            'people_seed': people_seed, 'world_seed': old_meta['seed'],
                            'skipped_old_names': collisions, 'drawn': drawn, 'keep_old_names': keep_old_names,
                            'homonyms_of_old': homonyms}
    with open(os.path.join(out_dir, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    shutil.copyfile(os.path.join(old_dir, 'tokenizer.json'), os.path.join(out_dir, 'tokenizer.json'))
    np.save(os.path.join(out_dir, 'bio_only.npy'), np.arange(n))
    np.save(os.path.join(out_dir, 'qa_people.npy'), np.zeros(0, dtype=np.int64))
    with open(os.path.join(out_dir, 'sample.txt'), 'w') as f:
        for text in sample_corpus(people, people_seed, limit=20):
            f.write(text.strip() + '\n')
    tag = first_tokens(people, out_dir)
    held, _ = sample_pairs(people, n_eval, compose_seed + 1000, tag=tag, allowed=np.arange(n))
    _dump_rows(out_dir, 'eval_pairs', render(people, held, compose_seed + 1000, tag))
    tokenize(out_dir, 'eval_pairs')
    return {'n': n, 'skipped_old_names': collisions, 'drawn': drawn, 'homonyms_of_old': homonyms, 'eval_pairs': len(held),
            'out': out_dir}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('old_stand')
    ap.add_argument('--n', type=int, default=20000)
    ap.add_argument('--people-seed', type=int, default=2)
    ap.add_argument('--n-eval', type=int, default=5000)
    ap.add_argument('--out', default=None)
    ap.add_argument('--keep-old-names', action='store_true', help='do not skip homonyms of old people (suffix h)')
    a = ap.parse_args(argv)
    out = a.out or f"{os.path.normpath(a.old_stand)}_acc{a.n // 1000}k_p{a.people_seed}{'h' if a.keep_old_names else ''}"
    print(json.dumps(write(a.old_stand, out, a.n, a.people_seed, n_eval=a.n_eval, keep_old_names=a.keep_old_names),
                     ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
