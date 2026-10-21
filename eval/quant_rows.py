"""
Rows of the memory at int8 / int4 on a finished arm C, without retraining (owner's request of 08.10,
phase 3.5): recall (worst attribute and profile, full evaluation on the bio-only people, as the gate)
and κ (eval_pairs, the phase-0 estimator untouched) with the memory table rounded onto a b-bit grid.

Only the table V (N × d_v) is quantized: symmetric absmax per row (one scale per row = per person,
fp16 in the byte count), the same rounding as eval/quantize.py; the backbone, W_g, W_o stay as stored.
Fake quantization: values are rounded and kept in fp32, so the evaluators run unchanged. The `ref`
precision is the stored table, recomputed here under the same conditions (device, dtype) -- the
control the quantized rows are read against.

    python eval/quant_rows.py out/p35_C_N80k_s1 --data $KNOWBITS_DATA_ROOT/bios/N80000_s1

Written atomically to quant_rows.json in the run directory (one key per precision).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from analysis.p3_gate import kappa                       # noqa: E402
from data.bios.loader import BiosData                    # noqa: E402
from data.bios.tokenizer import BPETokenizer, path_in    # noqa: E402
from eval import compose                                 # noqa: E402
from eval.by_passes import write_atomic                  # noqa: E402
from eval.invariance import load                         # noqa: E402
from eval.knowbits import BitsEvaluator                  # noqa: E402
from eval.quantize import quantize_tensor_               # noqa: E402

SCALE_BYTES = 2   # one fp16 scale per row


def table_bytes(n_rows, dv, bits):
    """ bytes of the table at `bits` per value; bits=16 -- bf16, no scale """
    if bits == 16:
        return n_rows * dv * 2
    return n_rows * (dv * bits // 8 + SCALE_BYTES)


@torch.no_grad()
def quantize_rows_(table, bits):
    return quantize_tensor_(table, bits=bits, per_row=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--data', required=True)
    ap.add_argument('--ckpt', default='ckpt.pt')
    ap.add_argument('--bits', nargs='+', type=int, default=[8, 4])
    ap.add_argument('--set', default='eval_pairs')
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args(argv)

    data = BiosData(a.data)
    people = np.load(os.path.join(a.data, 'bio_only.npy')).tolist()
    ev = BitsEvaluator(data, device=a.device, population=people)
    rows = [json.loads(l) for l in open(os.path.join(a.data, f'{a.set}.jsonl'))]
    tok = BPETokenizer.load(path_in(a.data))

    path = os.path.join(a.run_dir, 'quant_rows.json')
    out = json.load(open(path)) if os.path.exists(path) else {}
    for bits in [16] + list(a.bits):
        t0 = time.time()
        model, it = load(os.path.join(a.run_dir, a.ckpt), a.device)
        table = model.memory.table
        if bits != 16:
            quantize_rows_(table.data, bits)
        rel = None
        if bits != 16:
            ref, _ = load(os.path.join(a.run_dir, a.ckpt), 'cpu')
            v0 = ref.memory.table.data
            rel = float((table.data.cpu() - v0).norm() / v0.norm())
        rep = ev.evaluate(model, indices=ev.population)
        comp = compose.evaluate(model, rows, tok, a.device, a.batch_size)
        name = 'ref' if bits == 16 else f'int{bits}'
        out[f'{name}@{os.path.splitext(a.ckpt)[0]}'] = {
            'iter': it, 'bits': bits, 'rel_err': rel,
            'table_bytes': table_bytes(table.shape[0], table.shape[1], bits),
            'recall': min(rep['acc_by_attr'].values()),
            'recall_mean': sum(rep['acc_by_attr'].values()) / len(rep['acc_by_attr']),
            'recall_by_attr': rep['acc_by_attr'], 'n_persons': rep['n_persons'],
            'bits_per_person': rep['bits_per_person'],
            'kappa': kappa(comp['choice_accuracy']), 'choice_accuracy': comp['choice_accuracy'],
            'n_pairs': comp['n'],
        }
        write_atomic(path, out)
        r = out[f'{name}@{os.path.splitext(a.ckpt)[0]}']
        prof = ' '.join(f"{k[:5]} {100 * v:.2f}" for k, v in r['recall_by_attr'].items())
        print(f"{name:>5}: recall {100 * r['recall']:.2f} / {100 * r['recall_mean']:.2f} ({prof}), "
              f"κ {100 * r['kappa']:.1f}, бит/чел {r['bits_per_person']:.2f}, "
              f"таблица {r['table_bytes'] / 1e6:.2f} МБ"
              + (f", ‖ΔV‖/‖V‖ {rel:.4f}" if rel is not None else '')
              + f"  [{time.time() - t0:.0f} с]", flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
