"""
Budget accounting: FLOPs per token and parameters, both by the actual shapes.

Every comparison in this project is made at an equal budget, and the budget is always
named (the PLAN notes (not in this repository)): backbone parameters, all parameters, bytes at a stated precision,
FLOPs per token.  This module is the single place those numbers come from, so that a run
with a memory table or a learnable activation is counted the same way as the dense
baseline.

FLOPs follow the 6*N + 12*L*H*Q*T convention of GPT.estimate_mfu:
  - every nn.Linear inside a transformer block:   6 * in * out
  - lm_head (tied with wte):                      6 * n_embd * vocab_size
  - attention scores + aggregation:               12 * n_layer * n_embd * block_size
The 6 is forward + backward (2 * 3).  Embedding lookups and LayerNorm are not counted, as
is standard.

Parameters come in three counts, and the phase criteria of the PLAN notes (not in this repository) are read off the
first one:
  - total:    every trainable parameter, tied embeddings counted once (this is what
              "7B" means in Allen-Zhu & Li)
  - backbone: the transformer blocks only, no wte/wpe -- the column of the model table
              in the PLAN notes (not in this repository)
  - memory:   the hashed n-gram tables of Engram-lite (phase 1), zero until then
"""

import torch.nn as nn

def _block_linears(model):
    for m in model.transformer.h.modules():
        if isinstance(m, nn.Linear):
            yield m

def attention_flops_per_token(config):
    return (12 * config.n_layer * config.n_embd * config.block_size
            * getattr(config, 'loop_iters', 1))

def lm_head_flops_per_token(config):
    return 6 * config.n_embd * config.vocab_size

def memory_flops_per_token(model):
    """ Engram-lite projections and conv; the lookup itself is free. Phase 1. """
    mem = getattr(model, 'memory', None)
    return mem.flops_per_token() if mem is not None else 0

def flops_per_token(model):
    """ FLOPs per token of training (fwd+bwd).  Pass the raw model, not a DDP- or
    torch.compile-wrapped one. """
    cfg = model.config
    # a looped model runs the same blocks `loop_iters` times, so their cost multiplies while
    # the parameter count does not -- which is the whole point of the equal-FLOPs arm
    # (the PHASE3 notes (not in this repository)).
    loops = getattr(cfg, 'loop_iters', 1)
    # The memory is read on every pass only in arm D (`mem_reread`); arm C reads it once,
    # on the first pass, and paying three times for one lookup in the table would put the
    # two arms at different FLOPs on paper while the machine did the same work.
    mem_reads = loops if getattr(cfg, 'mem_reread', False) else 1
    # LoopLM (`loop_loss='mean'`) reads the logits after every pass, so its lm_head runs
    # `loops` times; the phase-3 loop reads them once, at the end.
    heads = loops if getattr(cfg, 'loop_loss', 'last') == 'mean' else 1
    return (loops * sum(6 * m.in_features * m.out_features for m in _block_linears(model))
            + heads * lm_head_flops_per_token(cfg) + attention_flops_per_token(cfg)
            + mem_reads * memory_flops_per_token(model))

def memory_params(model):
    """ (tables, the dense parts of the memory module). The tables are what phase 1 buys
    with its budget; the projections and the conv are ordinary weights that happen to live
    in the same module, and mixing them into the table count would blur the very slope the
    phase measures (the PLAN notes (not in this repository), "Фаза 1"). """
    mem = getattr(model, 'memory', None)
    if mem is None:
        return 0, 0
    tables = sum(p.numel() for p in mem.table_parameters())
    return tables, sum(p.numel() for p in mem.parameters()) - tables

def param_counts(model):
    """ Parameters by role. `nonembedding` is the budget phase 1 holds equal across
    branches: everything the model can store knowledge in except the embedding table,
    which is itself a 1-gram memory and therefore kept identical between branches. """
    total = sum(p.numel() for p in model.parameters())  # shared tensors counted once
    wte = model.transformer.wte.weight.numel()
    wpe = model.transformer.wpe.weight.numel()
    tables, mem_dense = memory_params(model)
    backbone = total - wte - wpe - tables - mem_dense
    return {'total': total, 'backbone': backbone, 'memory': tables,
            'memory_dense': mem_dense, 'embedding': wte + wpe,
            'nonembedding': backbone + tables + mem_dense}

def bytes_at(counts, backbone_bits=16, memory_bits=16):
    """ Model size in bytes when the backbone is stored at `backbone_bits` and the memory
    tables at `memory_bits` -- the denominator of the bits-per-byte metric of phase 1.
    Computed analytically: no quantized kernels are needed to report a size. """
    dense = counts['total'] - counts['memory']   # everything but the lookup tables
    return dense * backbone_bits / 8 + counts['memory'] * memory_bits / 8

def activation_ops_per_token(model):
    """ Elementwise operations the activations cost per token, exp and log as one each.

    Reported apart from `flops_per_token` on purpose (the DESIGN notes (not in this repository) section 4): these are
    transcendentals on h' elements per layer, not matmul FLOPs, so adding them into one
    number would both flatter and flatten the comparison.  A count under the stated
    convention, not a measurement.
    """
    import activations as _acts
    total = 0
    for block in model.transformer.h:
        mlp = block.mlp
        total += getattr(mlp, 'hidden', 4 * model.config.n_embd) * \
            _acts.elementwise_ops(getattr(mlp, 'act_kind', 'gelu'))
    return total


def activation_params(model):
    """ Parameters that live in the activations themselves (0 for GELU). """
    import activations as _acts
    return sum(_acts.act_params(getattr(b.mlp, 'act_kind', 'gelu'),
                                getattr(b.mlp, 'hidden', 4 * model.config.n_embd))
               for b in model.transformer.h)


def budget_summary(model):
    cfg = model.config
    counts = param_counts(model)
    fpt = flops_per_token(model)
    return {
        'params': counts,
        'params_M': {k: v / 1e6 for k, v in counts.items()},
        'bytes_bf16': bytes_at(counts),
        'bytes_int8_tables': bytes_at(counts, 16, 8),
        'bytes_int8': bytes_at(counts, 8, 8),
        'flops_per_token': fpt,
        'flops_lm_head': lm_head_flops_per_token(cfg),
        'flops_attention': attention_flops_per_token(cfg),
        'flops_memory': memory_flops_per_token(model) * (
            getattr(cfg, 'loop_iters', 1) if getattr(cfg, 'mem_reread', False) else 1),
        'act': getattr(cfg, 'act', 'gelu'),
        'act_hidden': getattr(model.transformer.h[0].mlp, 'hidden', 4 * cfg.n_embd),
        'act_params': activation_params(model),
        'act_ops_per_token': activation_ops_per_token(model) * getattr(cfg, 'loop_iters', 1),
        'loop_iters': getattr(cfg, 'loop_iters', 1),
        'loop_loss': getattr(cfg, 'loop_loss', 'last'),
    }

def print_budget_summary(model):
    s = budget_summary(model)
    p = s['params_M']
    print(f"params: total {p['total']:.3f}M = backbone {p['backbone']:.3f}M "
          f"+ embeddings {p['embedding']:.3f}M + tables {p['memory']:.3f}M "
          f"+ memory projections {p['memory_dense']:.3f}M "
          f"(non-embedding budget {p['nonembedding']:.3f}M)")
    print(f"flops/token: {s['flops_per_token']:,} "
          f"(lm_head {s['flops_lm_head']/s['flops_per_token']*100:.1f}%, "
          f"attention {s['flops_attention']/s['flops_per_token']*100:.1f}%, "
          f"memory {s['flops_memory']/s['flops_per_token']*100:.1f}%)")
    print(f"size: {s['bytes_bf16']/1e6:.2f} MB at bf16, {s['bytes_int8']/1e6:.2f} MB at int8")
    return s
