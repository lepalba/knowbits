"""
Phase 4a (docs/PHASE4.md): training on a mixed stream (data/phase4/mix.py) -- one epoch, every document once, batches of 2^18
tokens by gradient accumulation, cosine lr with warm-up, bf16, flash attention (SDPA).

    mem_mode   'none'       arm A / A0: the backbone alone
               'param'      step 0, M0 (owner 11.10): the table on the card as a parameter, plain Adam (betas of the backbone),
                            lr const mem_row_lr, wd 0, init N(0, mem_init_std^2); stage 1 of the memory in the module, from the tokens
               'bus'        arm M (section 1.4): the table on the HOST (memory_bus.RowStore: bf16 rows + our 8-bit Adam), the
                            candidates in the loader, the rows of micro-batch k+1 gathered and copied during step k (memory_bus.Bus);
                            the row gradients of the micro-batches of a step are summed on the host and applied once per step
                            (+ mem_cache_rows > 0: memory_bus.CacheBus -- bf16 copies of the hot rows on the card, read there;
                            placement only, the host update unchanged; works on the CPU too, which is the identity test)
               'cardstore'  the same store, gather and 8-bit Adam on the CARD -- the reference of the identity test (a)
    rows lr    constant (owner 11.10): mem_row_lr at every step, not scheduled

Writes out_dir/{log.csv, val.csv, config.json, result.json, ckpt.pt}; the host table of 'bus' -> rows.pt (rows, 8-bit states).

    python executables/python/train_p4.py config/p4_step0_M0.py
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
sys.argv = [a for a in sys.argv]

from csvlog import CsvLogger                                            # noqa: E402
from data.phase4.loader import Keys, Stream, localize                   # noqa: E402
from model import GPT, GPTConfig                                        # noqa: E402

# ---------------------------------------------------------------- config
out_dir = 'out/p4_run'
mix_dir = ''                       # data/phase4/mix.py output (relative to KNOWBITS_DATA_ROOT or absolute)
tokenizer = ''                     # data/phase4/tokenizer.py output
seed = 1
n_layer, loop_iters, n_embd, n_head = 3, 4, 384, 6
block_size = 1024
vocab_size = 16384
batch_tokens = 1 << 18
micro_batch = 16                   # rows of block_size per micro-batch
learning_rate = 1.5e-3
min_lr_frac = 0.1
warmup_frac = 0.03
warmup_steps = 0                   # > 0: warm-up in steps (phase 4a: 300), else warmup_frac of the run
weight_decay = 0.1
beta1, beta2 = 0.9, 0.95
grad_clip = 1.0
mem_mode = 'none'                  # none | param | bus | cardstore
mem_row_lr = 1e-2
mem_row_lr_mult = 0.0              # > 0 ('param' only; 2x2 of the row recipe, owner 15.10): the table's lr = the backbone's scheduled lr x this
                                   # (warm-up + cosine, as mem_lr_mult on bioS), instead of the constant mem_row_lr; still outside the clip
mem_init_std = 0.02
mem_dim = 0                        # d_v of the rows ('param' only; 2x2, owner 15.10); 0: n_embd
mem_window = 128                   # the causal window of the candidates (owner 11.10, section 1.3 amended); 0: none
mem_index = 'index_r1.npz'         # the index inside mix_dir (M-ent: index_r1_ent.npz)
mem_alias = ''                     # phase 4b, M-std-al: the alias table inside mix_dir (index_alias.npz); '' -- none (M-std)
mem_seed = 1235
max_steps = 0                      # 0: the whole epoch
mem_row_delay = 0                  # 0: exact per-step row update; 1: deterministic one-step delay (owner 11.10: measure both)
moe_experts = 0                    # MOE-38 (owner 28.10): E experts with a top-1 router in place of every MLP (model.MoE); 0 -- dense
moe_aux = 0.01                     # the coefficient of the Switch load-balance loss (summed over the layers)
moe_router_pre = ''                # MOE-38, arm 1 (owner 30.10): blocks (0-based, comma list) whose router reads the residual before the memory
moe_shared = False                 # MOE-38, arm 2 (owner 30.10): a shared FFN beside the routed experts in every layer
moe_routed_off = False             # test only: the routed experts off (with moe_shared -- the dense model bit for bit)
moe_seed = 4242                    # MOE-38, seeds 2 and 3 (owner 03.11): the routers' generator (arm 2: + 1 -- the routed experts); 4242 -- seed 1
mem_out_scale = 1.0                # test only: the memory's contribution times this (0 -- alpha . W_o m == 0; memory.eval_scale)
mem_online_perm = 6_000_000        # mem_keys = 'online' (arm M-std-cache, owner 28.10; data/phase4/online_index.py): the permanent rows
mem_online_temp = 2_000_000        # the temporary rows (LRU by the last encounter when full)
mem_online_wevict = 2000           # a temporary row not met for this many steps is evicted; 0 -- never (the admission test)
mem_online_hub_min = 10000         # the hub rule applies once a source has this many documents seen
mem_online_sketch = 27             # log2 of the width of the count-min sketch per source (depth 4); 0 -- exact counters
mem_rows_int8 = ''                 # phase 5a-0 (owner 07.11): the host rows in int8 with a per-row absmax scale -- 'nearest' / 'stochastic'
                                   # rounding after the 8-bit Adam step; 'off' -- the same path without quantization (the identity test); '' -- bf16
mem_cache_rows = 0                 # 'bus': a cache of hot rows on the card (owner 27.10; memory_bus.CacheBus) -- placement only, 0 = off
mem_cache_window = 16              # the policy: activations (micro-batches reading a row) summed over this many optimizer steps
mem_cache_every = 1                # the cache is re-chosen every this many steps (the rows a step updated are refreshed every step)
log_every = 10
eval_every = 0                     # val loss every k steps (0: only at the end)
eval_at_end = True
n_eval_pairs = 5000
n_swap = 2000                      # bio-only people per class for the row swap (section 4)
eval_loop_iters = (1, 2, 3, 4)     # κ by T (record)
save_ckpt = True
popqa = True                       # PopQA at the end of a run with text (4a)
eval_bios = True                   # the bioS evaluation at the end (κ, recall, swap; 4a); phase 4b: False -- val and PopQA only, κ-real separately
mem_keys = 'r1'                    # 'r1': the index of the mix (arms M); 'engram': arm G (owner 13.10) -- R0 BPE n-grams ending at t, hashed;
                                   # 'r1+engram': arm M+G (owner 15.10) -- both sets, G's table after R1's, one gate
mem_rows = 5083630                 # 'engram' only: the table size (the size of M's index)
wrap_epochs = False                # A-std-text-750 (owner 20.10): max_steps beyond one epoch -- the stream repeats in the same order
mem_wgrad = False                  # phase 4b, arm M-std-al-w (owner 17.10): the gradient into the memory's output at t times w(t+1) --
                                   # 1 if token t+1 lies in an admitted ENTITY key, is a digit, or is outside the top-`mem_wgrad_top` tokens
                                   # of the stream by frequency; else `mem_wgrad_low`. The forward and the backbone's loss are unchanged
mem_wgrad_low = 0.05
mem_wgrad_top = 2000
mem_wgrad_at = 'out'               # 'out': the whole output α·W_o·e (arm -w, 17.10); 'e': only the sum of rows (arm -wm, owner 18.10)
mem_wgrad_const = -1.0             # tests only: >= 0 -- w is this constant everywhere (w = 1: bitwise the arm without w; w = 0: rows frozen)
stop_ma_rule = False               # step 0 (owner 11.10): stop on the 20-step moving average of the train loss (data/phase4/stoprule.py)
smoke = False                      # release (owner 21.10): "the command runs" -- 50 steps, one sequence per step, val on 4 batches, no evaluation,
                                   # no checkpoint, out_dir + '_smoke'; without a GPU the bus becomes the card store (identical by the identity test)
stop_after = 0                     # release, reproducibility check (owner 21.10): stop after this many steps of the SAME run -- the schedule,
                                   # the data and the memory as for the full budget; no evaluation, no checkpoint, out_dir + '_repro'
mem_row_lr_df_max = 0              # phase 5b, arm M-lr-df (owner 08.11): > 0 -- rows with df = df_text + df_bio <= this get the lr mem_row_lr_df
mem_row_lr_df = 3e-2               #   (the others keep mem_row_lr); 0 -- off
mem_row_lr_count_max = 0           # phase 5b, arm M-lr-count-960 (owner 09.11): > 0 -- the updates 1 .. this of every row (its own 8-bit Adam
mem_row_lr_count = 3e-2            #   counter t, through the promotion of the online admission) at this lr, the later ones at mem_row_lr; 0 -- off
mem_row_lr_sqrt_a = 0.0            # phase 5b, the √t schedule (owner 10.11): > 0 -- the lr of a row's t-th update is max(mem_row_lr, a / √t), t its own
                                   #   counter (8-bit Adam's t behind the bus / card store; for 'param' -- memory_bus.RowLrSqrt); 0 -- off
mem_row_opt = ''                   # phase 5b (owner 10.11): 'adagrad' -- the rows of a 'param' table on a sparse AdaGrad (memory_bus.split_table_adagrad)
mem_row_adagrad_lr = 0.08          #   its η; eps -- torch's default
mem_row_adagrad_eps = 1e-10
mem_row_adagrad_acc = '8bit'       # phase 5b, M-adagrad-960 (owner 10.11): the rows behind the bus / card store on AdaGrad -- the host accumulator
                                   #   '8bit' (√acc blockwise, as v of Adam8bit) / 'fp16' / 'fp32' (memory_bus.AdaGradRows)
mem_row_lr_df_bio = False          # phase 5b, arm M-lr-bio-960 (owner 09.11): True -- only the rows with df_bio > 0 among them (no text-only rows)
mem_wgrad_oracle = ''              # phase 5b, arm M-mask-oracle (owner 08.11): the token labels of the stream (analysis/value_mask.py; 2 -- an attribute
                                   #   value of a biography): with mem_wgrad, w(t+1) = 1 where the target token is a value, else 0 (the generator as an oracle)
mem_init_rows = ''                 # phase 5b, arm M-dump-ft (owner 08.11): an npz (rows, vecs) of analysis/dump_rows.py -- those rows initialized to vecs
rows_save_adam = True              # phase 5a (owner 07.11): False -- rows.pt with the rows only (int8 + per-row scales, or bf16), without the 8-bit Adam
                                   # states (field adam_states in the file, rows_pt in result.json); memory_bus.load_rows reads both, init_from needs the states
rows_save_t = False                # phase 5b (owner 11.11, M-rec-wiki-oracle): also row_t.npy -- the update counter of every row at the end (8-bit Adam)
act_ckpt = False                   # phase 5a (owner 07.11): activation checkpointing by block (model.GPTConfig.act_ckpt) -- the card's memory at d = 2304
init_from = ''                     # owner 07.11 (the hypothesis "superfluous updates", (a) / (c) from the final state): a run dir -- the model from its
                                   # ckpt.pt, the rows and their 8-bit Adam states (with the per-row t) from its rows.pt; the backbone's AdamW starts
                                   # fresh (not saved), its lr constant at the schedule's last value (learning_rate * min_lr_frac); the stream from step 0
diag_updates = False               # the hypothesis "superfluous updates" (owner 07.11; analysis/p4_extra_updates.py), with stop_after only: the
                                   # counters of (a) the elements of the selected rows a step leaves unchanged and (c) their gradient by the label
                                   # of the read position (attribute value / biography / other document) -> result.json diag_updates
exec(open('configurator.py').read())

device = 'cuda' if torch.cuda.is_available() else 'cpu'
if smoke:
    max_steps, micro_batch, batch_tokens, warmup_steps = 50, 1, block_size, 5
    save_ckpt, popqa, eval_at_end, eval_every, wrap_epochs = False, False, False, 0, True
    out_dir = out_dir.rstrip('/') + '_smoke'
    if device == 'cpu' and mem_mode == 'bus':
        mem_mode = 'cardstore'
if stop_after:
    save_ckpt, popqa, eval_at_end = False, False, False
    out_dir = out_dir.rstrip('/') + '_repro'
dt_dev = 'cuda' if device == 'cuda' else 'cpu'
torch.manual_seed(seed)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
root = os.environ.get('KNOWBITS_DATA_ROOT', 'data')
mix = mix_dir if os.path.isabs(mix_dir) else os.path.join(root, mix_dir)
tok_path = tokenizer if os.path.isabs(tokenizer) else os.path.join(root, tokenizer)
out_dir = os.path.join(os.environ.get('KNOWBITS_OUT_ROOT', '.'), out_dir)
os.makedirs(out_dir, exist_ok=True)
memory = mem_mode != 'none'
stream = Stream(mix, block_size, micro_batch)
accum = batch_tokens // (micro_batch * block_size)
assert accum * micro_batch * block_size == batch_tokens
epoch_steps = stream.n_micro // accum
n_steps = epoch_steps if not max_steps else (max_steps if wrap_epochs else min(max_steps, epoch_steps))
epoch_micro = epoch_steps * accum                  # wrap_epochs: micro-batch k reads k mod epoch_micro (the same order every epoch)
warmup = warmup_steps if warmup_steps else max(1, int(warmup_frac * n_steps))

if memory and mem_keys == 'engram':
    from data.phase4.engram import EngramKeys
    keys = EngramKeys(mem_rows, seed=mem_seed)
elif memory and mem_keys == 'r1+engram':
    from data.phase4.engram import CombinedKeys, EngramKeys
    _r1 = Keys(mix, index=mem_index, window=mem_window, alias=mem_alias)
    keys = CombinedKeys(_r1, EngramKeys(mem_rows, seed=mem_seed, offset=_r1.n_rows))
elif memory and mem_keys == 'online':                   # arm M-std-cache (owner 28.10): the admission by df replaced by an online mechanism
    from data.phase4 import online_index
    _d0 = np.load(os.path.join(mix, 'docs.npz'))
    online = online_index.build(mix, _d0['offset'], _d0['source'], mem_online_perm, mem_online_temp, mem_online_wevict or None,
                                hub_min_docs=mem_online_hub_min, exact=not mem_online_sketch, width_log2=mem_online_sketch or 27)
    keys = online_index.OnlineKeys(mix, online, window=mem_window, index=mem_index)
    assert not mem_cache_rows and mem_row_delay == 0 and not wrap_epochs, 'the online admission: no row cache, the exact update, one epoch'
else:
    keys = Keys(mix, index=mem_index, window=mem_window, alias=mem_alias) if memory else None
online = online if memory and mem_keys == 'online' else None
tok_high = None
oracle_lab = (np.load(mem_wgrad_oracle if os.path.isabs(mem_wgrad_oracle) else os.path.join(root, mem_wgrad_oracle), mmap_mode='r')
              if memory and mem_wgrad and mem_wgrad_oracle else None)
if memory and mem_wgrad and not mem_wgrad_oracle:      # the per-token part of w: digits and the tokens outside the top-k of the stream
    from data.phase4.tokenizer import P4Tokenizer
    _voc = P4Tokenizer(tok_path).vocab
    _cnt = np.zeros(len(_voc), dtype=np.int64)
    for _a in range(0, len(stream.mm), 1 << 26):
        _cnt += np.bincount(np.asarray(stream.mm[_a:_a + (1 << 26)]), minlength=len(_voc))[:len(_voc)]
    _top = set(np.argsort(-_cnt, kind='stable')[:mem_wgrad_top].tolist())
    tok_high = torch.tensor([any(ch.isdigit() for ch in v) or i not in _top for i, v in enumerate(_voc)] + [False] * (vocab_size - len(_voc)))


def grad_weight(x, y, k=0):
    """ (B, T) float: w(t+1) of the gradient into m at t (arm M-std-al-w) """
    if mem_wgrad_oracle:                       # phase 5b (owner 08.11): 1 where the target token y_t (stream position pos + 1) is an attribute value
        pos = ((k % epoch_micro) * micro_batch + np.arange(micro_batch))[:, None] * block_size + np.arange(block_size)[None, :] + 1
        return torch.as_tensor(np.asarray(oracle_lab[pos]) == 2).float()
    if mem_wgrad_const >= 0:
        return torch.full(y.shape, float(mem_wgrad_const))
    z = torch.cat([x, y[:, -1:]], 1)
    hi = keys.entity_cover(z)[:, 1:] | tok_high[y]
    return torch.where(hi, torch.ones(y.shape), torch.full(y.shape, float(mem_wgrad_low)))


_docs = np.load(os.path.join(mix, 'docs.npz'))
doc_offset, doc_source = _docs['offset'], _docs['source']
cfg = dict(block_size=block_size, vocab_size=vocab_size, n_layer=n_layer, n_head=n_head, n_embd=n_embd, dropout=0.0, bias=False,
           loop_iters=loop_iters, loop_style='looplm', loop_loss='mean')
if act_ckpt:
    cfg.update(act_ckpt=True)
if moe_experts:
    cfg.update(moe_experts=moe_experts, moe_seed=moe_seed)
    if moe_router_pre:
        cfg.update(moe_router_pre=tuple(int(v) for v in str(moe_router_pre).replace(';', ',').split(',') if v.strip() != ''))   # CLI: '1;2'
    if moe_shared:
        cfg.update(moe_shared=True, moe_routed_off=bool(moe_routed_off))
if memory:
    cfg.update(memory=True, mem_kind='index', mem_index_read='sum', mem_layers=(1,), mem_pass=0, mem_dim=mem_dim or n_embd, mem_seed=mem_seed,
               mem_index_rows=keys.n_rows, mem_bus=mem_mode in ('bus', 'cardstore'), mem_init_std=mem_init_std, mem_lr_mult=1.0,
               mem_pad_id=0, mem_window=mem_window)
    if mem_keys in ('engram', 'r1+engram'):            # the events carry everything; no index, no lexicon in the module
        cfg.update(mem_key_rule='r0')
    else:
        cfg.update(mem_key_rule='r1', mem_wk_hashed=True, mem_wk_tuples=keys.n_tuples, mem_wk_words=keys.W)
model = GPT(GPTConfig(**cfg))
if memory and mem_out_scale != 1.0:                  # test only (owner 30.10): the memory's contribution scaled (0 -- alpha . W_o m == 0)
    model.memory.eval_scale = float(mem_out_scale)
    if mem_out_scale == 0:                              # its parameters then have zero gradients: out of the optimizer and the clip, so the
        for p_ in model.memory.parameters():            # norm of the clip sums the same tensors as the arm without memory (as the router at E = 1)
            p_.requires_grad_(False)
if memory and mem_keys == 'r1+engram':
    model.memory.split_nmax = keys.r1.nmax              # the trace splits e into the R1 and G parts (owner 15.10)
if memory:
    model.memory.grad_w_at = mem_wgrad_at
if memory and mem_keys == 'r1':
    model.memory.set_index(keys.codes.numpy())
    _k = np.zeros(vocab_size, dtype=np.int64)                 # token kinds padded to the model's vocabulary (PUNCT)
    _k[:len(keys.kinds)] = keys.kinds.numpy()
    model.memory.set_wordkeys(_k, keys.lex_hash.numpy(), keys.lex_id.numpy())
model.to(device)
optimizer = model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), dt_dev)
assert mem_mode == 'param' or (not mem_dim or mem_dim == n_embd) and not mem_row_lr_mult, 'mem_dim, mem_row_lr_mult: param only'
for g in optimizer.param_groups:
    g['const_lr'], g['table'] = None, False
if mem_mode == 'param':                               # the table group: constant lr, wd 0 (owner 11.10)
    optimizer.param_groups[-1]['table'] = True
    if mem_row_lr_mult:                               # the 2x2 (owner 15.10): lr x mult on the backbone's schedule
        optimizer.param_groups[-1]['lr_mult'] = float(mem_row_lr_mult)
    else:
        optimizer.param_groups[-1]['const_lr'] = mem_row_lr
        optimizer.param_groups[-1]['lr'] = mem_row_lr
store = bus = None
if mem_mode in ('bus', 'cardstore'):
    from memory_bus import Bus, RowStore
    store = RowStore(keys.n_rows, n_embd, device='cpu' if mem_mode == 'bus' else device, init_std=mem_init_std, lr=mem_row_lr,
                     seed=mem_seed, betas=(beta1, beta2), quant=mem_rows_int8,
                     row_opt=({'lr': float(mem_row_adagrad_lr), 'eps': float(mem_row_adagrad_eps), 'acc': mem_row_adagrad_acc} if mem_row_opt == 'adagrad' else None))
    max_rows = micro_batch * block_size * keys.nmax
    if mem_mode == 'bus' and mem_cache_rows:
        from memory_bus import CacheBus
        assert mem_row_delay == 0, 'the row cache keeps the exact update only (mem_row_delay = 0)'
        bus = CacheBus(store, max_rows, device, mem_cache_rows, window=mem_cache_window, every=mem_cache_every)
    else:
        bus = Bus(store, max_rows, device) if mem_mode == 'bus' else None
table_opt = None
if mem_row_opt:                                      # phase 5b, the rows on a sparse AdaGrad (owner 10.11): the floor stand (a param table) or behind the bus
    assert mem_row_opt == 'adagrad' and not mem_row_lr_sqrt_a and not mem_row_lr_mult and not mem_row_lr_df_max and not mem_row_lr_count_max, 'the rows on AdaGrad: no other row rule'
if mem_row_opt and store is not None:               # phase 5b, M-adagrad-960 (owner 10.11): AdaGradRows inside the RowStore
    assert not (mem_cache_rows or rows_save_adam or init_from or mem_keys == 'online'), 'the rows on AdaGrad behind the bus: the plain bus / card store, rows.pt without the states, no init_from, no online admission'
elif mem_row_opt:
    assert mem_mode == 'param', 'the rows on AdaGrad: a param table or rows behind the bus / card store'
    from memory_bus import split_table_adagrad
    table_opt = split_table_adagrad(optimizer, mem_row_adagrad_lr, mem_row_adagrad_eps)
backbone = [p for g in optimizer.param_groups if not g['table'] for p in g['params']]
if store is not None and mem_row_lr_df_max:         # phase 5b, arm M-lr-df (owner 08.11)
    _zi = np.load(os.path.join(mix, mem_index))
    _low = torch.as_tensor(((_zi['df_text'] + _zi['df_bio']) <= mem_row_lr_df_max) & ((_zi['df_bio'] > 0) | (not mem_row_lr_df_bio)))
    store.opt.lr_rows = torch.where(_low, torch.tensor(float(mem_row_lr_df)), torch.tensor(float(mem_row_lr))).float().to(store.device)
    lr_df_info = {'df_max': mem_row_lr_df_max, 'lr_low': mem_row_lr_df, 'lr_other': mem_row_lr, 'rows_low': int(_low.sum()), 'rows': int(len(_low)),
                  **({'df_bio_only': True} if mem_row_lr_df_bio else {})}
if store is not None and mem_row_lr_count_max:       # phase 5b, arm M-lr-count-960 (owner 09.11)
    store.opt.lr_count_max, store.opt.lr_count = int(mem_row_lr_count_max), float(mem_row_lr_count)
lr_sqrt = None
if memory and mem_row_lr_sqrt_a:                     # phase 5b, the √t schedule (owner 10.11)
    assert not (mem_row_lr_df_max or mem_row_lr_count_max), 'one per-row lr rule at a time'
    if store is not None:
        store.opt.lr_sqrt_a = float(mem_row_lr_sqrt_a)
    else:
        assert mem_mode == 'param' and not mem_row_lr_mult, 'the √t schedule: behind the bus, the card store, or a table with a constant lr'
        from memory_bus import RowLrSqrt
        lr_sqrt = RowLrSqrt(model.memory.table.shape[0], mem_row_lr_sqrt_a, mem_row_lr, device)
if memory and mem_init_rows:                       # phase 5b, arm M-dump-ft (owner 08.11): behind the bus / card store, or the table as a parameter
    _zr = np.load(mem_init_rows if os.path.isabs(mem_init_rows) else os.path.join(root, mem_init_rows))
    _ri = torch.as_tensor(_zr['rows'].astype(np.int64))
    _vv = torch.as_tensor(_zr['vecs'].astype(np.float32))
    if store is not None:
        assert store.rows is not None, 'mem_init_rows: bf16 rows'
        store.rows[_ri] = _vv.to(torch.bfloat16).to(store.device)
        _tab = store.rows
    else:
        assert mem_mode == 'param' and model.memory.table is not None, 'mem_init_rows: rows behind the bus, the card store or a parameter table'
        _tab = model.memory.table
        with torch.no_grad():
            _tab[_ri.to(_tab.device)] = _vv.to(_tab.dtype).to(_tab.device)
    init_rows_info = {'file': mem_init_rows, 'rows': int(len(_ri)), 'norm_mean': float(_tab[_ri.to(_tab.device)].float().norm(dim=-1).mean())}
if init_from:                                          # owner 07.11: the final state of a run (the model, the rows and their 8-bit Adam states)
    _src = init_from if os.path.isabs(init_from) else os.path.join(os.environ.get('KNOWBITS_OUT_ROOT', '.'), init_from)
    model.load_state_dict(torch.load(os.path.join(_src, 'ckpt.pt'), map_location=device)['model'])
    if store is not None:
        assert not mem_cache_rows, 'init_from: the rows behind the plain bus or the card store'
        _z = torch.load(os.path.join(_src, 'rows.pt'), map_location='cpu', mmap=True)
        assert ('rows_q' in _z) == (store.rows is None), 'init_from: the same row storage (bf16 / int8) as the source run'
        assert _z.get('adam_states', True) and 'm_q' in _z, 'init_from: the source rows.pt was saved without the 8-bit Adam states'
        if store.rows is not None:
            store.rows.copy_(_z['rows'])
        else:
            store.q.copy_(_z['rows_q'])
            store.qs.copy_(_z['rows_scale'])
        for _n in ('m_q', 'v_q', 'm_s', 'v_s', 't'):
            getattr(store.opt, _n).copy_(_z[_n])
        del _z
xu_counts = xu_shares = xu_lab = xu_info = None
if diag_updates:                                       # owner 07.11: the selected rows -- full-name rows of the bio-only people of E = 10 / 30
    from analysis import p4_extra_updates as xu
    from data.phase4.evaluate import stand_of
    from data.phase4.tokenizer import P4Tokenizer
    assert stop_after and store is not None and model.memory.read == 'sum', 'diag_updates: stop_after, rows behind the bus or the card store, I-sum'
    _xs = stand_of(mix)
    _xt = P4Tokenizer(tok_path)
    _sc = xu.selection(Keys(mix, index=mem_index, window=0, alias=mem_alias), _xt, _xs, os.path.join(mix, mem_index))   # (a): E and the text rows
    _sg = torch.where((_sc == 10) | (_sc == 30), _sc, torch.zeros_like(_sc))      # (c): the full-name rows of E = 10 / 30 only
    xu_counts, xu_shares = xu.UpdateCounts(), xu.GradShares(_sg.to(device))
    store.diag = (_sc.to(store.device), xu_counts)
    xu_lab, _xm = xu.markup(mix, stop_after * accum * micro_batch * block_size, _xs, _xt)
    xu_info = {'selected_rows': {str(int(e)): int((_sc == e).sum()) for e in torch.unique(_sc).tolist() if e}, 'markup': _xm, 'init_from': init_from,
               'tokens_by_label': dict(zip(xu.LABELS, np.bincount(xu_lab, minlength=3).tolist()))}
    model.memory.diag = []

json.dump({k: v for k, v in globals().items() if k in (
    'mix_dir', 'tokenizer', 'seed', 'n_layer', 'loop_iters', 'n_embd', 'n_head', 'block_size', 'vocab_size', 'batch_tokens',
    'micro_batch', 'learning_rate', 'min_lr_frac', 'warmup_frac', 'warmup_steps', 'weight_decay', 'beta1', 'beta2', 'grad_clip', 'mem_mode',
    'mem_row_lr', 'mem_row_lr_mult', 'mem_init_std', 'mem_dim', 'mem_seed', 'mem_row_delay', 'mem_window', 'mem_index', 'mem_alias', 'eval_bios', 'mem_keys', 'mem_rows', 'stop_ma_rule', 'mem_wgrad', 'mem_wgrad_low', 'mem_wgrad_top', 'mem_wgrad_at', 'mem_wgrad_const', 'wrap_epochs', 'smoke', 'stop_after', 'mem_cache_rows', 'mem_rows_int8', 'mem_cache_window', 'mem_cache_every', 'mem_online_perm', 'mem_online_temp',
    'mem_online_wevict', 'mem_online_hub_min', 'mem_online_sketch', 'moe_experts', 'moe_aux', 'moe_router_pre', 'moe_shared', 'moe_routed_off', 'moe_seed', 'mem_out_scale', 'diag_updates', 'init_from', 'act_ckpt', 'rows_save_adam', 'rows_save_t', 'mem_row_lr_df_max', 'mem_row_lr_df', 'mem_row_lr_df_bio', 'mem_row_lr_count_max', 'mem_row_lr_count', 'mem_row_lr_sqrt_a', 'mem_row_opt', 'mem_row_adagrad_lr', 'mem_row_adagrad_eps', 'mem_row_adagrad_acc', 'mem_wgrad_oracle', 'mem_init_rows')} | {'n_steps': n_steps, 'accum': accum, 'warmup': warmup,
    'params': sum(p.numel() for p in model.parameters()), 'rows': keys.n_rows if keys else 0}, open(os.path.join(out_dir, 'config.json'), 'w'),
    indent=1)
print(f'steps {n_steps}, accum {accum} x {micro_batch} x {block_size}, warmup {warmup}; params {sum(p.numel() for p in model.parameters()):,};'
      f' memory {mem_mode}' + (f', rows {keys.n_rows:,}' if keys else ''), flush=True)


losses = []
stop_rule = None
if stop_ma_rule:
    from data.phase4.stoprule import MovingAverageDivergence
    stop_rule = MovingAverageDivergence(window=20, margin=0.3, patience=50)


def lr_at(step):
    if init_from:                              # owner 07.11: from a final state -- the backbone at the schedule's last value
        return learning_rate * min_lr_frac
    if step < warmup:
        return learning_rate * (step + 1) / warmup
    r = (step - warmup) / max(1, n_steps - warmup)
    return learning_rate * (min_lr_frac + (1 - min_lr_frac) * 0.5 * (1 + math.cos(math.pi * r)))


# ---------------------------------------------------------------- the micro-batch pipeline
from concurrent.futures import ThreadPoolExecutor                       # noqa: E402

pool = ThreadPoolExecutor(max_workers=1)


def is_text(k):
    """ (B, T) bool: the position's document is FineWeb text (source 0 of docs.npz) """
    k = k % epoch_micro
    pos = (k * micro_batch + np.arange(micro_batch))[:, None] * block_size + np.arange(block_size)[None, :]
    return torch.as_tensor(doc_source[np.searchsorted(doc_offset, pos, side='right') - 1] == 0)


def prepare(k):
    """ CPU: tokens, events, unique rows of micro-batch k """
    x, y = stream.micro(k % epoch_micro)
    if online is not None:                     # in data order: the boundary decisions at a step's first micro-batch, then the counting
        if k % accum == 0 and k:
            online.boundary(k // accum)
        online.observe(k * micro_batch * block_size, x.reshape(-1).numpy())
    gw = grad_weight(x, y, k) if memory and mem_wgrad else None
    if mem_mode in ('bus', 'cardstore'):
        ev_row, ev_pos, ev_end = keys.events(x)
        u, loc = localize(ev_row)
        return x, y, u, loc, ev_pos, ev_end, gw
    return x, y, None, None, None, None, gw


class StepGrads:
    """ the row gradients of one optimizer step, summed over its micro-batches (host or card) """

    def __init__(self):
        self.parts = []

    def add(self, rows, grad):
        self.parts.append((rows, grad))

    def total(self):
        rows = torch.cat([r for r, _ in self.parts])
        grad = torch.cat([g.float() for _, g in self.parts])
        u, inv = torch.unique(rows, return_inverse=True)
        acc = torch.zeros(len(u), grad.shape[1], dtype=torch.float32, device=grad.device)
        acc.index_add_(0, inv.to(grad.device), grad)
        self.parts = []
        return u, acc


train_log = CsvLogger(os.path.join(out_dir, 'log.csv'), ['step', 'tokens', 'loss', 'lr', 'grad_norm', 'ms_per_step', 'tokens_per_s',
                                                          'rows_per_micro', 'bytes_h2d', 'bytes_d2h', 'm_norm_text', 'm_norm_bios',
                                                          'alpha_text', 'alpha_bios', 'm_r1_text', 'm_r1_bios', 'm_g_text',
                                                          'm_g_bios', 'g_share_text', 'g_share_bios', 'timestamp']
                      + (['cache_hit'] if mem_mode == 'bus' and mem_cache_rows else [])
                      + (['moe_aux', 'moe_entropy', 'moe_max_share'] if moe_experts else []))      # MoE: the balance loss, the router's entropy      # the share of row reads served by the card cache
val_log = CsvLogger(os.path.join(out_dir, 'val.csv'), ['step', 'tokens', 'val_loss', 'timestamp'])
ONLINE_FIELDS = ('perm', 'temp', 'read', 'temp_created', 'promoted_from_temp', 'promoted_direct', 'evicted_window', 'evicted_capacity',
                 'repromoted', 'hub_now', 'evicted_not_promoted', 'ever_evicted', 'docs_text', 'docs_bio')
online_log = CsvLogger(os.path.join(out_dir, 'online.csv'), ['step', *ONLINE_FIELDS]) if online is not None else None


def with_rows(x, rows_fn):
    """ eval helper for 'bus' / 'cardstore': compute the events of x and hand the gathered rows to the module """
    ev_row, ev_pos, ev_end = keys.events(x.cpu())
    u, loc = localize(ev_row)
    model.memory.ext = (loc.to(device), ev_pos.to(device), rows_fn(u), None if ev_end is None else ev_end.to(device))


def row_fetch(u):
    return store.gather(u.to(store.device)).to(device)


class Eval(torch.nn.Module):
    """ the model as eval/compose.py and eval/popqa.py call it: forward(x) -> (logits, loss); the rows of the table come in per call """

    def __init__(self):
        super().__init__()
        self.config = model.config

    def forward(self, x, targets=None, loop_iters=None):
        if mem_mode in ('bus', 'cardstore'):
            with_rows(x, row_fetch)
        try:
            return model(x, targets, loop_iters=loop_iters)
        finally:
            if memory:
                model.memory.ext = None


@torch.no_grad()
def val_loss(n_micro=40):
    vs = Stream(mix, block_size, micro_batch, split='val')
    model.eval()
    tot = 0.0
    n = min(n_micro, vs.n_micro)
    for k in range(n):
        x, y = vs.micro(k)
        with torch.autocast(dt_dev, dtype=torch.bfloat16):
            _, loss = Eval()(x.to(device), y.to(device))
        tot += float(loss)
    model.train()
    return tot / max(1, n)


# ---------------------------------------------------------------- training
# the rows' update (owner 11.10): mem_row_delay = 0 -- one 8-bit Adam step over the rows of a step at its end, the gathers of the next
# step wait for it (the semantics of a table on the card); 1 -- deterministic one-step delay: the update of step s is applied after
# the last gather of step s+1 and before the first gather of step s+2
total_micro = n_steps * accum
t_start = time.time()
fut = pool.submit(prepare, 0)
cur = fut.result()
fut = pool.submit(prepare, 1) if total_micro > 1 else None
if bus is None and mem_mode == 'cardstore':
    from memory_bus import CardBus
    bus = CardBus(store)
if bus is not None:
    bus.prefetch(0, cur[2])
k = 0
moe_counts = torch.zeros(n_layer, max(moe_experts, 1))          # MoE: tokens per (layer, expert) over the run, and over its last 10 %
moe_counts_tail = torch.zeros(n_layer, max(moe_experts, 1))
bus_t = []                              # per step: the bus timers (memory_bus.StepTiming) + the wait for the host update
grads, held = StepGrads(), None         # held: the previous step's gradients (delay 1)
upd = None                              # the running update (delay 1)
for step in range(n_steps):
    t0 = time.time()
    lr = lr_at(step)
    for g in optimizer.param_groups:
        g['lr'] = g['const_lr'] if g['const_lr'] is not None else lr * g.get('lr_mult', 1.0)
    loss_acc, rows_acc = 0.0, 0
    moe_aux_acc, moe_ent_acc = 0.0, 0.0
    deferred = None
    diag = dict(m_norm_text='', m_norm_bios='', alpha_text='', alpha_bios='', m_r1_text='', m_r1_bios='', m_g_text='', m_g_bios='',
                g_share_text='', g_share_bios='')
    log_now = step % log_every == 0 or step == n_steps - 1
    for micro in range(accum):
        x, y, u, loc, ev_pos, ev_end, gw = cur
        rows_leaf = bus.take(k) if bus is not None else None
        nxt = k + 1
        nd = None
        if nxt < total_micro:
            nd = fut.result()
            fut = pool.submit(prepare, nxt + 1) if nxt + 1 < total_micro else None
            if bus is not None:
                if micro < accum - 1:
                    bus.prefetch(nxt, nd[2])
                    if mem_row_delay == 1 and micro == accum - 2 and held is not None:
                        bus.wait_get(nxt)                       # the last gather of this step is done:
                        upd = bus.end_step(held)                # apply the previous step's update now
                        held = None
                else:
                    deferred = nd                               # the next step's first gather -- after the update
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if rows_leaf is not None:
            model.memory.ext = (loc.to(device), ev_pos.to(device), rows_leaf, None if ev_end is None else ev_end.to(device))
            rows_acc += len(u)
        if gw is not None:
            model.memory.grad_w = gw.to(device, non_blocking=True)
        trace_now = memory and log_now and micro == 0
        if trace_now:                          # diagnostics (owner 11.10): |m_t| and alpha on text vs bioS positions
            model.memory.trace = []
        with torch.autocast(dt_dev, dtype=torch.bfloat16):
            _, loss = model(x, y)
        if trace_now:
            tr = [t_ for t_ in model.memory.trace if t_['it'] == 0][0]
            model.memory.trace = None
            valid = tr['valid'].cpu()
            txt = is_text(k)
            mn = tr['q'].float().norm(dim=-1).cpu()
            al = tr['alpha'].float().cpu()
            for nm, m in (('text', txt & valid), ('bios', ~txt & valid)):
                diag[f'm_norm_{nm}'] = float(mn[m].mean()) if m.any() else ''
                diag[f'alpha_{nm}'] = float(al[m].mean()) if m.any() else ''
                if 'q_r1' in tr and m.any():                 # M+G: |e_R1|, |e_G| and the share of G in |e_R1| + |e_G| (owner 15.10)
                    n1 = tr['q_r1'].float().norm(dim=-1).cpu()[m]
                    n2 = tr['q_g'].float().norm(dim=-1).cpu()[m]
                    diag[f'm_r1_{nm}'], diag[f'm_g_{nm}'] = float(n1.mean()), float(n2.mean())
                    diag[f'g_share_{nm}'] = float((n2 / (n1 + n2).clamp_min(1e-12)).mean())
        if moe_experts:                        # the Switch balance loss of every layer; the logged loss stays the LM loss
            _blocks = model.transformer.h
            _aux = sum(b.mlp.aux for b in _blocks)
            ((loss + moe_aux * _aux) / accum).backward()
            with torch.no_grad():
                _c = torch.stack([b.mlp.stats[0] for b in _blocks]).cpu()
                moe_counts += _c
                if step >= int(0.9 * n_steps):
                    moe_counts_tail += _c
                moe_aux_acc += float(_aux) / accum
                moe_ent_acc += float(torch.stack([b.mlp.stats[1] for b in _blocks]).mean()) / accum
        else:
            (loss / accum).backward()
        if xu_shares is not None and rows_leaf is not None:   # owner 07.11 (c): the gradient of the selected rows by the label of position t
            _e, _r, _m = model.memory.diag.pop()
            assert not model.memory.diag
            if _e is not None and _e.grad is not None:
                _pos = ((k % epoch_micro) * micro_batch + np.arange(micro_batch))[:, None] * block_size + np.arange(block_size)[None, :]
                xu_shares.micro(_e.grad, _r, _m, u.to(device), torch.as_tensor(xu_lab[_pos].astype(np.int64)).to(device))
        if gw is not None:
            model.memory.grad_w = None
        loss_acc += float(loss) / accum
        if rows_leaf is not None:
            model.memory.ext = None
            bus.give(k, rows_leaf.grad if rows_leaf.grad is not None else torch.zeros_like(rows_leaf), accumulate=grads)
        cur = nd
        k += 1
    if xu_shares is not None:
        xu_shares.end_step()
    gn = float(torch.nn.utils.clip_grad_norm_(backbone, grad_clip))
    if lr_sqrt is not None:
        lr_sqrt.before(model.memory.table)
    optimizer.step()
    if lr_sqrt is not None:
        lr_sqrt.after(model.memory.table)
    if table_opt is not None:
        table_opt.step()
        table_opt.zero_grad(set_to_none=True)
    optimizer.zero_grad(set_to_none=True)
    if bus is not None:
        if mem_row_delay == 0:
            t_w = time.time()
            bus.end_step(grads).result()
            wait_step = (time.time() - t_w) * 1000.0
            grads = StepGrads()
        else:
            if upd is not None:
                upd.result()
                upd = None
            if accum == 1 and held is not None:                 # no window inside a one-micro step: apply before the gather
                bus.end_step(held).result()
                held = None
            held, grads = grads, StepGrads()
        if online is not None:                 # the content moves of the next step's boundary: after the host update, before its first read
            online_index.apply_moves(store, online.moves.pop(step + 1, []), mem_init_std, mem_seed)
        if deferred is not None:
            bus.prefetch(k, deferred[2])
    if device == 'cuda':
        torch.cuda.synchronize()
    dt = time.time() - t0
    if hasattr(bus, 'timing'):                 # the bus's share of the step (owner 27.10): timers only
        bus_t.append(dict(bus.timing.snapshot(), wait_step_ms=wait_step if mem_row_delay == 0 else 0.0, step_ms=1000 * dt))
    if log_now:
        if mem_mode == 'bus' and mem_cache_rows:
            diag['cache_hit'] = bus.last_step_hit
        if moe_experts:
            _last = torch.stack([b.mlp.stats[0] for b in model.transformer.h])
            diag.update(moe_aux=moe_aux_acc, moe_entropy=moe_ent_acc, moe_max_share=float((_last / _last.sum(1, keepdim=True).clamp_min(1)).max(1).values.mean()))
        train_log.log(**diag, step=step, tokens=(step + 1) * batch_tokens, loss=loss_acc, lr=lr, grad_norm=gn, ms_per_step=1000 * dt,
                      tokens_per_s=batch_tokens / dt, rows_per_micro=rows_acc / accum if memory else 0,
                      bytes_h2d=bus.bytes_h2d if bus else 0, bytes_d2h=bus.bytes_d2h if bus else 0,
                      timestamp=time.strftime('%Y-%m-%dT%H:%M:%S'))
        print(f'step {step}: loss {loss_acc:.4f}, lr {lr:.2e}, {1000 * dt:.0f} ms, {batch_tokens / dt:,.0f} tok/s', flush=True)
        if online_log is not None:
            _os = online.stats()
            online_log.log(step=step, **{f: _os[f] for f in ONLINE_FIELDS})
    losses.append(loss_acc)
    if stop_rule is not None:
        why = stop_rule.update(loss_acc)
        if why:
            print(f'!! the stop rule of step 0: {why}', flush=True)
            open(os.path.join(out_dir, 'DIVERGED'), 'w').write(f'step {step}: {why}\n')
            raise SystemExit(3)
    if not math.isfinite(loss_acc):
        print('!! NaN -- the stop rule', flush=True)
        open(os.path.join(out_dir, 'DIVERGED'), 'w').write(f'step {step}: loss {loss_acc}\n')
        raise SystemExit(3)
    if eval_every and step and step % eval_every == 0:
        val_log.log(step=step, tokens=(step + 1) * batch_tokens, val_loss=val_loss(), timestamp=time.strftime('%Y-%m-%dT%H:%M:%S'))
    if stop_after and step + 1 >= stop_after:
        break
if bus is not None:
    if held is not None:
        bus.end_step(held).result()
    bus.drain()
res = {'steps': n_steps, 'seconds': round(time.time() - t_start, 1), 'final_loss': loss_acc, 'losses': losses}
if stop_after:
    res['stopped_after'] = step + 1
if store is not None and mem_row_lr_df_max:
    res['lr_df'] = lr_df_info
if table_opt is not None:                          # the rows on AdaGrad: the state per row, the rows ever updated
    _acc = table_opt.state[model.memory.table]['sum']
    res['row_opt'] = {'name': 'adagrad', 'lr': float(mem_row_adagrad_lr), 'eps': float(mem_row_adagrad_eps), 'lr_decay': 0.0,
                      'state_bytes_per_row': int(_acc.shape[1] * _acc.element_size()), 'rows': int(_acc.shape[0]),
                      'rows_updated': int((_acc > 0).any(1).sum()), 'elements_updated_share': float((_acc > 0).float().mean())}
if mem_row_opt and store is not None:            # M-adagrad-960 (owner 10.11): the state per row and the step of the rows at the end
    _t = store.opt.t.cpu()
    _rep = [store.opt.step_report(torch.arange(a_, min(a_ + (1 << 16), store.n_rows), device=store.device)) for a_ in range(0, store.n_rows, 1 << 16)]
    _lt, _lm = torch.cat([x[0].cpu() for x in _rep]), torch.cat([x[1].cpu() for x in _rep])
    np.save(os.path.join(out_dir, 'row_t.npy'), _t.numpy().astype(np.int32))                 # per row: the report by class
    np.save(os.path.join(out_dir, 'row_last_move.npy'), _lm.numpy().astype(np.float32))      # NaN -- never updated

    def _dist(x):
        x = x[~torch.isnan(x)].double()
        if not len(x):
            return {}
        xs = x[::max(1, len(x) // 1000000)]
        return {'quantiles': {str(q_): float(torch.quantile(xs, q_ / 100)) for q_ in (1, 10, 50, 90, 99)}, 'below_1e-2_share': float((x < 1e-2).double().mean())}
    res['row_opt'] = {'name': 'adagrad', 'lr': float(mem_row_adagrad_lr), 'eps': float(mem_row_adagrad_eps), 'lr_decay': 0.0, 'acc': mem_row_adagrad_acc,
                      'state_bytes_per_row': int(store.opt.bytes_per_row()), 'rows': int(len(_t)), 'rows_updated': int((_t > 0).sum()),
                      'lr_over_sqrt_t': _dist(_lt), 'last_move': _dist(_lm)}
if rows_save_t and store is not None and not mem_row_opt:   # owner 11.11: the 8-bit Adam counter of every row (AdaGrad rows write row_t.npy anyway)
    np.save(os.path.join(out_dir, 'row_t.npy'), store.opt.t.cpu().numpy().astype(np.int32))
if memory and mem_row_lr_sqrt_a:                  # the √t schedule: rows by their counter at the end
    _t = (store.opt.t if store is not None else lr_sqrt.t).cpu()
    _ts = (float(mem_row_lr_sqrt_a) / float(mem_row_lr)) ** 2
    res['lr_sqrt'] = {'a': float(mem_row_lr_sqrt_a), 'lr_inf': float(mem_row_lr), 't_switch': _ts, 'rows': int(len(_t)), 'rows_t0': int((_t == 0).sum()),
                      'rows_t_le_switch': int(((_t > 0) & (_t <= _ts)).sum()), 'rows_t_gt_switch': int((_t > _ts).sum())}
if store is not None and mem_row_lr_count_max:      # rows by their counter at the end: never updated / within the first updates / past them
    _t = store.opt.t.cpu()
    res['lr_count'] = {'t_max': int(mem_row_lr_count_max), 'lr_low': float(mem_row_lr_count), 'lr_other': float(mem_row_lr), 'rows': int(len(_t)),
                       'rows_t0': int((_t == 0).sum()), 'rows_t_le_max': int(((_t > 0) & (_t <= mem_row_lr_count_max)).sum()),
                       'rows_t_gt_max': int((_t > mem_row_lr_count_max).sum())}
if memory and mem_init_rows:
    res['init_rows'] = init_rows_info
if xu_counts is not None:                       # owner 07.11, the hypothesis "superfluous updates": (a) and (c) of the operationalization
    res['diag_updates'] = xu_info | {'a_unchanged': xu_counts.result(), 'c_grad': xu_shares.result()}
if device == 'cuda':
    res['cuda_peak_gb'] = torch.cuda.max_memory_allocated() / 1e9   # the card's peak (owner 27.10: the size of the row cache)
if moe_experts:                                 # MOE-38: the share of tokens per expert (by layer) and its entropy, the run and its last 10 %
    def _share(c):
        s_ = c / c.sum(1, keepdim=True).clamp_min(1)
        return {'share': s_.tolist(), 'share_entropy_bits': (-(s_ * s_.clamp_min(1e-12).log2()).sum(1)).tolist()}
    res['moe'] = {'experts': moe_experts, 'aux': moe_aux, 'run': _share(moe_counts), 'last_10pct': _share(moe_counts_tail),
                  'params_total': sum(p.numel() for p in model.parameters()),
                  'params_active_per_token': sum(p.numel() for n_, p in model.named_parameters() if '.experts.' not in n_ or '.experts.0.' in n_)}
if online is not None:
    res['online'] = online.stats()
    online.save(os.path.join(out_dir, 'online_state.npz'))
if bus_t:                                       # medians over the steps from 100 on (all steps of a shorter run)
    tail = bus_t[100:] or bus_t
    res['bus_timing'] = {key: float(np.median([t_[key] for t_ in tail])) for key in tail[0]} | {'steps': len(tail), 'from_step': len(bus_t) - len(tail)}
if store is not None and mem_rows_int8:          # phase 5a-0: the bytes of the table on the host (int8 + scales) and of the optimizer's states
    res['host_table'] = {'quant': mem_rows_int8, 'table_bytes': store.table_bytes(), 'adam_bytes': store.n_rows * store.opt.bytes_per_row()}
if mem_mode == 'bus' and mem_cache_rows:
    res['cache'] = {'rows': mem_cache_rows, 'window': mem_cache_window, 'every': mem_cache_every, 'hit_rate': bus.hit_rate(), 'reads': bus.reads,
                    'hits': bus.hits, 'uploads': bus.uploads, 'bytes_h2d': bus.bytes_h2d, 'bytes_d2h': bus.bytes_d2h}
if save_ckpt:
    torch.save({'model': model.state_dict(), 'model_args': cfg, 'step': n_steps}, os.path.join(out_dir, 'ckpt.pt'))
    if store is not None:
        if store.rows is not None:
            table = {'rows': store.rows.cpu()}
        else:                                   # phase 5a-0 (owner 07.11): the int8 rows and their per-row scales, not dequantized (memory_bus.load_rows reads them)
            table = {'rows_q': store.q.cpu(), 'rows_scale': store.qs.cpu()}
        adam = {'m_q': store.opt.m_q.cpu(), 'v_q': store.opt.v_q.cpu(), 'm_s': store.opt.m_s.cpu(), 'v_s': store.opt.v_s.cpu(),
                't': store.opt.t.cpu()} if rows_save_adam else {}
        torch.save(table | adam | {'adam_states': bool(rows_save_adam)}, os.path.join(out_dir, 'rows.pt'))
        res['rows_pt'] = {'adam_states': bool(rows_save_adam), 'bytes': os.path.getsize(os.path.join(out_dir, 'rows.pt'))}   # owner 07.11
if smoke:
    res['val_loss_smoke'] = val_loss(4)                                     # 4 val batches: the evaluation path runs
if eval_at_end:
    from data.phase4.evaluate import evaluate_all
    _vs = Stream(mix, block_size, micro_batch, split='val')
    res['val_loss'] = val_loss(_vs.n_micro) if _vs.n_micro else None          # the whole held-out slice of FineWeb-Edu
    if res['val_loss'] is not None:
        val_log.log(step=n_steps, tokens=n_steps * batch_tokens, val_loss=res['val_loss'], timestamp=time.strftime('%Y-%m-%dT%H:%M:%S'))
    swap = None
    if memory:                                         # G (owner 13.10): the swap over the BPE n-grams inside the name (evaluate.engram_slots)
        if mem_mode == 'param':
            swap = (keys, lambda u: model.memory.table[u.to(device)])
        else:
            swap = (keys, row_fetch)
    if eval_bios:
        res.update(evaluate_all(Eval(), model, mix, tok_path, device, n_eval_pairs, swap=swap, n_swap=n_swap, loop_iters=eval_loop_iters))
    if _vs.n_micro and popqa:                                               # PopQA -- record only (section 4), arms with text
        from data.phase4.tokenizer import P4Tokenizer
        from eval import popqa as pq
        _r3 = os.path.join(mix, 'r3_popqa.npz')
        if memory and isinstance(keys, Keys) and os.path.exists(_r3):          # phase 4b: R3 on the PopQA queries only (owner 15.10)
            _z = np.load(_r3)
            keys.install(dict(zip(_z['hash'].tolist(), _z['id'].tolist())))
            res['r3_popqa'] = json.load(open(os.path.join(mix, 'r3_popqa.json')))
        model.eval()
        with torch.no_grad(), torch.autocast(dt_dev, dtype=torch.bfloat16):
            r = pq.evaluate(Eval(), P4Tokenizer(tok_path), pq.load(), device)
        res['popqa'] = {k: v for k, v in r.items() if k != 'examples'} | {'examples': r['examples'][:5]}
json.dump(res, open(os.path.join(out_dir, 'result.json'), 'w'), indent=1)
print(json.dumps(res, ensure_ascii=False)[:2000], flush=True)
