"""
Post-training int8 quantization, for the bits-per-byte half of the question.

Result 8 of "Physics 3.3" says the capacity of a dense model survives int8; phase 0 checks
that on our code (the PLAN notes (not in this repository): R must not drop by more than 10%), and phase 1 needs the
same machinery for the memory tables, where bits per *byte* is the metric that decides
whether a table beats weights.

Fake quantization only: weights are rounded onto an int8 grid and kept in fp32, so the
estimator runs unchanged and the reported size comes from flops.bytes_at() analytically.
No int8 kernels are involved and none are needed -- this measures capacity, not speed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flops import bytes_at, param_counts  # noqa: E402

def quantize_tensor_(w, bits=8, per_row=True):
    """ Symmetric absmax quantization, per output channel (per row) by default. """
    qmax = 2 ** (bits - 1) - 1
    if per_row and w.dim() == 2:
        scale = w.abs().amax(dim=1, keepdim=True) / qmax
    else:
        scale = w.abs().amax() / qmax
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    w.copy_(torch.round(w / scale).clamp(-qmax, qmax) * scale)
    return w

@torch.no_grad()
def quantize_backbone_(model, bits=8):
    """ Every Linear inside the transformer blocks, in place.  Embeddings are left alone:
    they are the tokenizer's, not the knowledge's, and phase 1 needs the split anyway. """
    n = 0
    for m in model.transformer.h.modules():
        if isinstance(m, nn.Linear):
            quantize_tensor_(m.weight.data, bits)
            n += m.weight.numel()
    return n

@torch.no_grad()
def quantize_memory_(model, bits=8):
    """ The Engram-lite tables, per row (one row = one hashed n-gram).  Phase 1. """
    mem = getattr(model, 'memory', None)
    if mem is None:
        return 0
    n = 0
    for p in mem.tables_parameters() if hasattr(mem, 'tables_parameters') else mem.parameters():
        quantize_tensor_(p.data, bits)
        n += p.numel()
    return n

def size_report(model, backbone_bits, memory_bits):
    counts = param_counts(model)
    return {'backbone_bits': backbone_bits, 'memory_bits': memory_bits,
            'bytes': bytes_at(counts, backbone_bits, memory_bits)}

def main(run_dir, subsample=0):
    from data.bios.loader import BiosData
    from eval.knowbits import BitsEvaluator, add_ratios, format_report
    from model import GPT, GPTConfig

    with open(os.path.join(run_dir, 'config.json')) as f:
        cfg = json.load(f)
    bios = BiosData(cfg['bios']['dir'], block_size=cfg['config']['block_size'])
    ckpt = torch.load(os.path.join(run_dir, 'ckpt.pt'), map_location='cpu', weights_only=False)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    indices = None if subsample else range(len(bios.people))
    ev = BitsEvaluator(bios, device=device, subsample=subsample or 2000)

    out = {}
    for name, backbone_bits, memory_bits in (('bf16', 16, 16), ('int8', 8, 8)):
        model = GPT(GPTConfig(**ckpt['model_args']))
        model.load_state_dict(ckpt['model'])
        if backbone_bits == 8:
            quantize_backbone_(model, 8)
            quantize_memory_(model, 8)
        model.to(device)
        rep = add_ratios(ev.evaluate(model, indices=indices), param_counts(model))
        rep.update(size_report(model, backbone_bits, memory_bits))
        rep['bits_per_byte'] = rep['bits_dataset'] / rep['bytes']
        out[name] = rep
        print(f"--- {name}")
        print(format_report(rep))
        print(f"  {rep['bytes']/1e6:.2f} MB -> {rep['bits_per_byte']:.3f} bits per byte")
    drop = 1 - out['int8']['bits_dataset'] / max(out['bf16']['bits_dataset'], 1e-9)
    out['int8_drop'] = drop
    print(f"int8 loses {drop*100:.2f}% of the stored bits "
          f"({'within' if drop <= 0.10 else 'OUTSIDE'} the 10% the phase-0 criterion allows)")
    with open(os.path.join(run_dir, 'bits_quantized.json'), 'w') as f:
        json.dump(out, f, indent=1)
    return out

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='int8 PTQ and the bits-per-byte report')
    ap.add_argument('run_dir')
    ap.add_argument('--subsample', type=int, default=0, help='0 = all N people')
    args = ap.parse_args()
    main(args.run_dir, args.subsample)
