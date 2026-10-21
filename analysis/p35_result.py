"""
One result file per phase-3.5 run (the PHASE35 notes (not in this repository) section 4), assembled from what the run and
its evaluations left in the run directory:

    python analysis/p35_result.py out/p35_cal_N40k_s1 results/p35_cal_N40k_s1.json

Every table of the phase carries the columns of section 4, so every result file does:
params backbone / memory / total (config.json budget), GPU-resident (gpu_resident.json, see
analysis/gpu_resident.py -- the memory apart, with its placement), FLOP per token and its ratio
to R3′ (the same formula, flops.py, on R3′'s shapes), recall of the SYSTEM at the full budget
(worst attribute, last record of bits.jsonl -- the knowledge gate of the phase), κ bio-only and
κ QA (compose.json), κ by T (by_passes.json, when computed), the address swap
(swap_address.json, when computed), bits per person and bits per backbone parameter (the phase-0
estimator, last record of bits.jsonl), and with --ref the bits per memory parameter against the
A runs of the same stand (bits_per_memory_param). Missing pieces are null and named on stdout.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.p3_gate import RECALL_MIN, kappa   # noqa: E402
from eval.by_passes import write_atomic          # noqa: E402

# R3′ (config/rv_R3p_s1_lr1.5e-3.py): the backbone of every arm but B, the FLOP reference
R3P = dict(n_layer=2, n_head=2, n_embd=222, block_size=512, vocab_size=8192, bias=False,
           dropout=0.0, loop_iters=3, loop_style='looplm', loop_loss='mean')


def r3p_flops(vocab_size=8192, block_size=512):
    import contextlib
    import io
    import torch
    from flops import flops_per_token
    from model import GPT, GPTConfig
    with torch.device('meta'), contextlib.redirect_stdout(io.StringIO()):   # GPT() prints its size
        model = GPT(GPTConfig(**(R3P | {'vocab_size': vocab_size, 'block_size': block_size})))
    return flops_per_token(model)


def jload(run, name):
    p = os.path.join(run, name)
    return json.load(open(p)) if os.path.exists(p) else None


def last_bits(run):
    """ The last bits.jsonl record with an accuracy (the full evaluation at the end of a run). """
    p = os.path.join(run, 'bits.jsonl')
    if not os.path.exists(p):
        return None
    recs = [json.loads(l) for l in open(p) if l.strip()]
    recs = [r for r in recs if r.get('acc_by_attr')]
    return recs[-1] if recs else None


def bits_per_memory_param(mem_runs, ref_runs):
    """ Section 4: bits per memory parameter = (bits of the system with memory − bits of the
    system A without it) / parameters of the memory tables -- the estimator of phase 0 on both,
    `bits_dataset` of the last record of bits.jsonl (bits/person on bio-only people × N). The
    memory's own projections (W_g, W_o) are not in the denominator, as R_memory of phase 1.
    Both sides must be on the same stand (N). -> {'mean': (mean mem − mean ref) / params,
    'per_run': [(bits_i − mean ref) / params], 'params': tables, 'ref_bits_mean': ...} """
    mem = [(build(r)) for r in mem_runs]
    ref = [(build(r)) for r in ref_runs]
    ns = {x['N'] for x in mem + ref}
    assert len(ns) == 1, f'different stands: N = {sorted(ns, key=str)}'
    params = {x['params']['memory'] for x in mem}
    assert len(params) == 1 and params != {None} and params != {0}, params
    p = params.pop()
    ref_bits = [x['bits_dataset'] for x in ref]
    mem_bits = [x['bits_dataset'] for x in mem]
    assert None not in ref_bits + mem_bits, 'a run without a bits record'
    ref_mean = sum(ref_bits) / len(ref_bits)
    return {'mean': (sum(mem_bits) / len(mem_bits) - ref_mean) / p,
            'per_run': [(b - ref_mean) / p for b in mem_bits],
            'params': p, 'ref_bits_mean': ref_mean, 'mem_bits': mem_bits,
            'ref_runs': [x['run'] for x in ref]}


def build(run):
    cfg = jload(run, 'config.json') or {}
    budget = cfg.get('budget') or {}
    params = budget.get('params') or {}
    comp = jload(run, 'compose.json') or {}
    k = lambda key: None if key not in comp else kappa(comp[key].get('choice_accuracy',
                                                                     comp[key]['accuracy']))
    bits = last_bits(run)
    bp = jload(run, 'by_passes.json')
    swap = jload(run, 'swap_address.json')
    gpu = jload(run, 'gpu_resident.json')
    inv = jload(run, 'invariance.json')
    diag = jload(run, 'diag_step3.json')
    bios = cfg.get('bios') or {}
    fpt = budget.get('flops_per_token')
    ref = r3p_flops(bios.get('vocab_size') or 8192) if fpt else None
    rc = None if bits is None else min(bits['acc_by_attr'].values())
    return {
        'run': os.path.basename(os.path.normpath(run)),
        'git_hash': cfg.get('git_hash'), 'config': cfg.get('config'),
        'N': bios.get('N'), 'exposures': bios.get('exposures'), 'max_iters': cfg.get('max_iters'),
        'params': {'backbone': params.get('backbone'), 'memory': params.get('memory'),
                   'memory_dense': params.get('memory_dense'),
                   'embedding': params.get('embedding'), 'total': params.get('total')},
        'gpu_resident': gpu,
        'flops_per_token': fpt, 'flops_rel_r3p': None if not fpt else fpt / ref,
        # recall -- the worst attribute (the N* rule and the gate); recall_mean and the profile by
        # attribute next to it (owner, 03.10: the profile is what the memory has to repair)
        'recall': rc, 'recall_by_attr': None if bits is None else bits['acc_by_attr'],
        'recall_mean': None if bits is None else
        sum(bits['acc_by_attr'].values()) / len(bits['acc_by_attr']),
        'recall_full_eval': None if bits is None else bool(bits.get('full')),
        'recall_n_persons': None if bits is None else bits.get('n_persons'),
        'knowledge_gate': None if rc is None else rc >= RECALL_MIN,
        'kappa': k('eval_pairs'), 'kappa_qa': k('eval_qa'),
        'kappa_by_T': None if bp is None else {T: v['kappa'] for T, v in bp['by_T'].items()},
        'swap': None if swap is None else {'all': swap['all'], 'by_attr': swap['by_attr']},
        # STEP3 §3.1 (PHASE35 §4): acc@1 by m -- eval/invariance.py, per checkpoint; by h --
        # eval/diag_step3.py at the end (hidden state at the block outputs and after the memory)
        'acc1_m': None if inv is None else {k: {'at_iter': v['at_iter'], 'pass': v['pass'],
                                                 **v['primary']} for k, v in inv.items()},
        'acc1_h': None if diag is None else diag.get('primary_hidden'),
        'memory_read': None if diag is None else diag.get('primary_memory'),
        'bits_per_person': None if bits is None else bits['bits_per_person'],
        'bits_dataset': None if bits is None else bits['bits_dataset'],
        'bits_per_backbone_param': None if bits is None else bits.get('R_backbone'),
        'bits_iter': None if bits is None else bits.get('iter'),
    }


def main(run, out, ref_runs=()):
    res = build(run)
    res['bits_per_memory_param'] = None
    if ref_runs:
        res['bits_per_memory_param'] = bits_per_memory_param([run], ref_runs)['mean']
        res['bits_ref_runs'] = [os.path.basename(os.path.normpath(r)) for r in ref_runs]
    missing = [k for k in ('kappa', 'kappa_qa', 'recall', 'gpu_resident', 'flops_per_token')
               if res[k] is None]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    write_atomic(out, res)
    f = lambda x: '—' if x is None else f'{100 * x:.1f}'
    g = res['gpu_resident'] or {}
    mb = lambda v: '—' if v is None else f'{v / 2**20:.1f}'
    prof = ' '.join(f"{a[:5]} {100 * v:.1f}" for a, v in (res['recall_by_attr'] or {}).items())
    print(f"{res['run']}: N {res['N']}, recall {f(res['recall'])} (среднее {f(res['recall_mean'])}; "
          f"{prof}), κ {f(res['kappa'])}, "
          f"κ QA {f(res['kappa_qa'])}, бит/чел {res['bits_per_person'] or 0:.2f}, "
          f"бит/параметр backbone {res['bits_per_backbone_param'] or 0:.3f}, "
          f"FLOP ×{res['flops_rel_r3p'] or 0:.3f} R3′, GPU {mb(g.get('gpu_resident'))} МБ, "
          f"память {mb(g.get('memory_bf16'))} МБ [{g.get('memory_placement')}]"
          + ('' if res['bits_per_memory_param'] is None else
             f", бит на параметр памяти {res['bits_per_memory_param']:.3f}")
          + (f"  [нет: {', '.join(missing)}]" if missing else ''))


if __name__ == '__main__':
    # python analysis/p35_result.py RUN OUT [--ref A_RUN ...]   (A at the same N: bits per
    # memory parameter against the mean of the A runs)
    args = sys.argv[1:]
    refs = args[args.index('--ref') + 1:] if '--ref' in args else []
    main(args[0], args[1], refs)
