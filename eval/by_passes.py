"""
κ and recall of one looped checkpoint at several numbers of passes (owner's decision of
30.09 night): the direct answer to "does the loop do anything for transport", without the
noise between runs -- the same weights, run for T = 1, 2, 3, 4 passes.

    python eval/by_passes.py out/rv_R3p_s1_lr1.5e-3 --data $KNOWBITS_DATA_ROOT/bios/N20000_s1

κ comes from eval/compose.py (keys eval_pairs_loop<T>, eval_qa_loop<T> in compose.json, the
same evaluator); recall is the canonical one of phase 0 on ALL bio-only people, worst
attribute, with the model's pass count set to T. Written atomically to by_passes.json.
Evaluation only: nothing is trained.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.bios.loader import BiosData            # noqa: E402
from eval import compose                         # noqa: E402
from eval.knowbits import BitsEvaluator          # noqa: E402
from model import GPT, GPTConfig                 # noqa: E402


def kappa_of(stored, key):
    rep = stored.get(key)
    return None if rep is None else 2 * rep.get('choice_accuracy', rep['accuracy']) - 1


def write_atomic(path, data):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--data', required=True)
    ap.add_argument('--passes', type=int, nargs='+', default=[1, 2, 3, 4])
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--limit', type=int, default=0, help='pairs per set (tests only)')
    ap.add_argument('--persons', type=int, default=0, help='recall subsample (tests only)')
    a = ap.parse_args(argv)

    for T in a.passes:
        for s in ('eval_pairs', 'eval_qa'):
            extra = ['--limit', str(a.limit)] if a.limit else []
            compose.main([a.run_dir, '--data', a.data, '--set', s, '--loop-iters', str(T),
                          '--device', a.device] + extra)
    stored = json.load(open(os.path.join(a.run_dir, 'compose.json')))

    ckpt = torch.load(os.path.join(a.run_dir, 'ckpt.pt'), map_location=a.device,
                      weights_only=False)
    model = GPT(GPTConfig(**ckpt['model_args']))
    model.load_state_dict({k[len('_orig_mod.'):] if k.startswith('_orig_mod.') else k: v
                           for k, v in ckpt['model'].items()})
    model.eval().to(a.device)
    trained_T = model.config.loop_iters
    bios = BiosData(a.data, block_size=model.config.block_size)
    bio_path = os.path.join(a.data, 'bio_only.npy')
    people = np.load(bio_path).tolist() if os.path.exists(bio_path) else None
    ev = BitsEvaluator(bios, device=a.device, population=people,
                       subsample=a.persons or 2000)
    who = ev.subsample if a.persons else ev.population

    out = {'run': os.path.basename(os.path.normpath(a.run_dir)), 'trained_T': trained_T,
           'at_iter': ckpt.get('iter_num'), 'evaluator_sha': compose.evaluator_sha(),
           'n_persons': len(who), 'by_T': {}}
    for T in a.passes:
        model.config.loop_iters = T
        rep = ev.evaluate(model, indices=who)
        acc = rep['acc_by_attr']
        out['by_T'][str(T)] = {
            'kappa': kappa_of(stored, f'eval_pairs_loop{T}'),
            'kappa_qa': kappa_of(stored, f'eval_qa_loop{T}'),
            'recall': min(acc.values()), 'acc_by_attr': acc,
            'bits_per_person': rep.get('bits_per_person')}
    model.config.loop_iters = trained_T
    write_atomic(os.path.join(a.run_dir, 'by_passes.json'), out)
    fmt = lambda x: '—' if x is None else f'{100 * x:6.1f} %'
    print(f"{out['run']} (обучена на T = {trained_T}):")
    for T in a.passes:
        r = out['by_T'][str(T)]
        print(f"  T = {T}: κ {fmt(r['kappa'])}, κ QA {fmt(r['kappa_qa'])}, "
              f"recall {fmt(r['recall'])}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
