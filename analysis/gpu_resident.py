"""
Phase 3.5 (the PHASE35 notes (not in this repository) section 4): the GPU-resident column, required in every table of
the phase. The memory is reported apart from what has to sit on the GPU, with a mark whether it
can live behind the bus (its address is known from the tokens, so its row can be prefetched
while the backbone computes) or cannot (a latent address exists only once h is computed).

    python analysis/gpu_resident.py RUN_DIR            # -> RUN_DIR/gpu_resident.json

Fields (bytes):
    params_bf16          every parameter except the memory tables, at bf16: blocks, embeddings,
                         ln_f, and the memory's own projections (W_g, W_o) -- they are on the
                         compute path
    memory_bf16          the memory tables at bf16 (0 without memory)
    memory_placement     'behind_bus' (address from tokens: person / name / n-gram key),
                         'gpu' (latent address), None without memory
    act_infer            MEASURED, CUDA only: peak allocated during a no-grad forward of one
                         micro-batch (batch_size × block_size of the run) of the model cast to
                         bf16, minus what was allocated before it -- the activations of a batch
    act_train_peak       MEASURED, CUDA only: absolute peak of forward + backward of one
                         micro-batch in the training setting (fp32 weights, bf16 autocast):
                         weights, their bf16 casts, activations and gradients; no optimizer state
    gpu_resident         params_bf16 + act_infer (+ memory_bf16 when it cannot live behind the bus)
On a machine without CUDA the measured fields are None, and so is gpu_resident.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from flops import param_counts                    # noqa: E402

BF16 = 2


def placement(model):
    mem = getattr(model, 'memory', None)
    if mem is None:
        return None
    return 'gpu' if getattr(mem, 'key', None) == 'latent' else 'behind_bus'


@torch.no_grad()
def _act_infer(model, x):
    m = model.to(torch.bfloat16)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    m(x)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - base


def _train_peak(model, x):
    m = model.float().train()
    for p in m.parameters():
        p.grad = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        _, loss = m(x, x)
    loss.backward()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    for p in m.parameters():
        p.grad = None
    m.eval()
    return peak


def resident(model, batch_size, block_size, device='cpu'):
    """ The column for one model; `model` is moved to `device` and back to fp32 eval. """
    counts = param_counts(model)
    out = {'params_bf16': (counts['total'] - counts['memory']) * BF16,
           'memory_bf16': counts['memory'] * BF16,
           'memory_placement': placement(model),
           'batch': [batch_size, block_size],
           'act_infer': None, 'act_train_peak': None, 'gpu_resident': None}
    if not str(device).startswith('cuda') or not torch.cuda.is_available():
        return out
    model.to(device)
    x = torch.randint(0, model.config.vocab_size, (batch_size, block_size), device=device)
    out['act_train_peak'] = _train_peak(model, x)
    out['act_infer'] = _act_infer(model, x)
    model.float().eval()
    out['gpu_resident'] = (out['params_bf16'] + out['act_infer']
                           + (out['memory_bf16'] if out['memory_placement'] == 'gpu' else 0))
    out['device'] = torch.cuda.get_device_name(device)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args(argv)
    from eval.ablate_memory import load
    model, ckpt = load(a.run_dir, 'cpu')
    cfg = ckpt.get('config', {})
    out = resident(model, cfg.get('batch_size', 64), model.config.block_size, a.device)
    out['run'] = os.path.basename(os.path.normpath(a.run_dir))
    path = os.path.join(a.run_dir, 'gpu_resident.json')
    with open(path + '.tmp', 'w') as f:
        json.dump(out, f, indent=2)
    os.replace(path + '.tmp', path)
    mb = lambda v: '—' if v is None else f'{v / 2**20:.1f} МБ'
    print(f"{out['run']}: GPU-резидентно {mb(out['gpu_resident'])} (параметры {mb(out['params_bf16'])} "
          f"+ активации на батч {mb(out['act_infer'])}); память {mb(out['memory_bf16'])} "
          f"[{out['memory_placement']}]; пик обучения на микробатч {mb(out['act_train_peak'])}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
