"""
Training loop: nanoGPT plus the bioS stand.

Two data modes:
  dataset='bios'  -- biographies rendered on the fly (data/bios/loader.py).  The budget is
                     given in *exposures*: `exposures=1000` means every biography is shown
                     exactly 1000 times, in a different sentence order and with different
                     templates each time.  max_iters is derived from that and printed at
                     startup, along with the parameter counts and FLOPs per token.
  anything else   -- the nanoGPT memmap path (<data_root>/<dataset>/{train,val}.bin).

Logs, per the DESIGN notes (not in this repository) section 6: log.csv, val.csv, bits.jsonl, config.json in out_dir.
No wandb.

    python train.py config/p0_bios20k_4-4.py --seed=1 --out_dir=out/p0_bios20k_4-4_dense_s1
"""

import os
import json
import time
import datetime
import math
import pickle
import subprocess
from contextlib import nullcontext

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group

import sys as _sys
# executables/python/ -> the repo root: the root modules (model, flops, memory, ...) and data/ import from there, and the configs
# exec config/*.py and write out/ by paths relative to the root, as before the move to executables/ (owner, 10.10)
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_sys.path.insert(0, _ROOT)
os.chdir(_ROOT)
from model import GPTConfig, GPT
from flops import flops_per_token, budget_summary, print_budget_summary, param_counts
from memory import memory_grad_norm
import diverge
from csvlog import CsvLogger

# -----------------------------------------------------------------------------
# default config values
# I/O
out_dir = 'out'
eval_interval = 250
log_interval = 10
eval_iters = 40
eval_only = False # if True, script exits right after the first eval
always_save_checkpoint = True # if True, always save a checkpoint after each eval
# Keep a snapshot every N iterations under ckpt_iter<N>.pt, in addition to the rolling
# ckpt.pt. 0 = off, which is what every run before 15.09 did -- and why no phase-2 run has a
# trajectory: `always_save_checkpoint` overwrites one file, so a finished run can only ever
# be evaluated at its end point. Phase 2 needs trajectories to tell two things apart that
# look identical at the end point: an arm that *reaches a higher accuracy* and an arm that
# *crosses the long-chain transition earlier*. Each snapshot costs ~365 MB at 28M parameters
# (weights and optimizer state), so ~2.9 GB per run at 500.
ckpt_every = 0
ckpt_at = ()          # extra weight-only snapshots at these iterations (step 3: ¼, ½, ¾ budget)
init_from = 'scratch' # 'scratch' or 'resume'
# data. both roots default to the repo itself; point them elsewhere (e.g. a mounted SSD)
# with KNOWBITS_DATA_ROOT / KNOWBITS_OUT_ROOT, or with --data_root= / --out_root=
data_root = os.environ.get('KNOWBITS_DATA_ROOT', 'data')
out_root = os.environ.get('KNOWBITS_OUT_ROOT', '')
dataset = 'bios'
bios_n = 20000        # N of bioS(N); the dataset directory is data/bios/N<bios_n>_s<bios_seed>
bios_seed = 1         # seed of the *data* (names, attributes), separate from the run seed
bios_dir = ''         # overrides the derived dataset directory
questions = 'questions'   # какой набор вопросов подмешивается (Фаза 3b: 'questions_ctx')
exposures = 1000      # how many times each biography is shown over the run
bits_eval_persons = 2000  # subsample for the during-training bit estimate
bits_eval_final_full = True   # final estimate over all N
gradient_accumulation_steps = 1
batch_size = 64       # micro-batch size
block_size = 512
# model
n_layer = 4
n_head = 4
n_embd = 256
dropout = 0.0
bias = False
# Engram-lite (memory.py); memory=False is the dense baseline, bit-identical to nanoGPT
act = 'gelu'                  # activations/, the DESIGN notes (not in this repository) section 4
loop_iters = 1                # looped depth, the PHASE3 notes (not in this repository); 1 = ordinary model
mem_reread = False            # arm D: re-read the table on every loop pass, own gate per pass
loop_loss = 'last'            # 'mean': LoopLM, loss after every pass (REVISION_2909 section 2)
loop_style = 'rdepth'         # 'looplm': no input injection, shared norms (REVISION_2909 section 2)
memory = False
mem_params = 0        # parameter budget for the hashed tables
mem_dim = 64
mem_heads = 4
mem_ngrams = (2, 3)   # suffix lengths used as keys; K heads each
mem_lr_mult = 5.0
mem_conv = True       # False: W_V = 0, no conv -- the revision's table (REVISION_2909 4.1)
mem_ref = False       # Engram reference points (01.10): N(0,1) rows, sign·sqrt gate
mem_key = 'ngram'     # 'name': R6', oracle key -- first three tokens of the last name seen
mem_seed = 1234
mem_kind = 'hash'     # 'latent': step 3, key-value memory with a latent query (the STEP3 notes (not in this repository));
                      # 'person': phase 3.5 arms C, C′ -- one row per person (the PHASE35 notes (not in this repository))
mem_pass = 0          # pass (0-based) of a once-read memory; C′: 2 with mem_layers=(0,)
mem_index = ''        # step 4 (the INDEX notes (not in this repository)), mem_kind='index': the index file inside the stand, e.g. index_s1.npz
mem_index_read = 'att'  # step 4: 'att' -- I-att, 'sum' -- I-sum
mem_index_max = False   # step 4, I-att-max (the INDEX notes (not in this repository) section 1.4): maximal active entity n-grams only
mem_index_recency = False   # step 4, I-att-max-rec (section 1.5): bias b[bucket(t - t_i)] on the candidate logits
mem_index_form = 'form_s1.npz'  # the token-type statistics of the form rule (data/bios/form_stats.py), for I-att-max
mem_index_column = ''   # step 4: the stage-1 column (shards per epoch, data/bios/index_column.py) inside the stand;
                        # '' -- no column: the memory computes stage 1 from the batch tokens (owner, 08.10 evening)
mem_key_rule = 'r0'     # step 6 (the KEYS notes (not in this repository)): 'r0' -- token n-gram keys (step 4); 'r1' -- word n-gram keys with the lexicon and
                        # the alias table of the index file (data/bios_ru/index_r1.py)
accum_from = ''         # step 5 (the INDEX notes (not in this repository) section 5): a finished index-memory run (relative to out_root, like out_dir);
                        # its weights are loaded into a model whose index is the GROWN one (mem_index, data/bios/index_grow.py),
                        # everything but the new rows is frozen, the old rows get a zero gradient (memory.accumulation_init)
accum_train_old = False # step 5b (owner, 10.10): ALL rows trainable (old ones too), the reader frozen; False -- 5a, old rows frozen
lmem_slots = 2048
lmem_dk = 64
lmem_dv = 128
lmem_topk = 4
lmem_tau = 0.05           # M4: initial temperature of the full softmax over fixed keys
lmem_frozen_addr = False  # M5: the addressing (W_q, τ) frozen, only values, W_o, W_g learn
latent_val_batches = 4    # val batches for the slot-usage log of the latent memory
latent_probe_people = 256 # bio-only people in the α-by-position probe
mem_layers = ()       # blocks to attach after; () -> spec default. At least one block must
                      # follow the memory, or the retrieved row cannot reach the values.
seed = 1
# adamw optimizer
learning_rate = 1e-3
max_iters = 0         # 0 with dataset='bios' means "derive it from exposures"
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0
# learning rate decay settings
decay_lr = True
warmup_frac = 0.02    # warmup as a fraction of max_iters (nanoGPT's warmup_iters if > 0)
warmup_iters = 0
lr_decay_iters = 0    # 0 means max_iters
min_lr = 0.0          # 0 means learning_rate / 10
# 'cosine' (nanoGPT default) or 'wsd' -- warmup, then a constant plateau, then decay over the
# last `decay_frac` of the run. WSD is what lets a run be *extended*: under cosine the answer
# at 1.0B tokens only exists for a schedule that ended at 1.0B, so asking the same question at
# 1.5B means training again from scratch. With a plateau, one run answers at every point where
# a decay could have been started, and the trajectory is comparable along its whole length.
lr_schedule = 'cosine'
decay_frac = 0.2      # wsd only: share of max_iters spent decaying to min_lr
# DDP settings
backend = 'nccl'
# system
device = 'cuda'
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float32'
compile = True
smoke = False         # release (owner 21.10): "the command runs" -- 50 steps of one sequence, val on 4 batches, the bit estimate on
                      # 16 people, no checkpoint, out_dir + '_smoke'; without a GPU on the CPU, eager, fp32 (as train_p4 --smoke)
# -----------------------------------------------------------------------------
config_keys = [k for k,v in globals().items() if not k.startswith('_') and isinstance(v, (int, float, bool, str))]
exec(open('configurator.py').read()) # overrides from command line or config file
if smoke:
    max_iters, batch_size, gradient_accumulation_steps, warmup_iters = 49, 1, 1, 5   # iterations 0..49
    eval_iters, eval_interval, log_interval = 4, 10 ** 9, 1        # val at the start and at the end only
    bits_eval_persons, bits_eval_final_full, latent_val_batches, latent_probe_people = 16, False, 1, 16
    always_save_checkpoint, ckpt_every, ckpt_at = False, 0, ()
    out_dir = out_dir.rstrip('/') + '_smoke'
    if not torch.cuda.is_available():
        device, dtype, compile = 'cpu', 'float32', False
if out_root:
    out_dir = os.path.join(out_root, out_dir) # keep run names as written in the configs
config = {k: globals()[k] for k in config_keys}
# -----------------------------------------------------------------------------

ddp = int(os.environ.get('RANK', -1)) != -1
if ddp:
    init_process_group(backend=backend)
    ddp_rank = int(os.environ['RANK'])
    ddp_local_rank = int(os.environ['LOCAL_RANK'])
    ddp_world_size = int(os.environ['WORLD_SIZE'])
    device = f'cuda:{ddp_local_rank}'
    torch.cuda.set_device(device)
    master_process = ddp_rank == 0
    seed_offset = ddp_rank
    assert gradient_accumulation_steps % ddp_world_size == 0
    gradient_accumulation_steps //= ddp_world_size
else:
    master_process = True
    seed_offset = 0
    ddp_world_size = 1
rows_per_iter = gradient_accumulation_steps * ddp_world_size * batch_size
tokens_per_iter = rows_per_iter * block_size

if master_process:
    os.makedirs(out_dir, exist_ok=True)
torch.manual_seed(seed + seed_offset)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
device_type = 'cuda' if 'cuda' in device else 'cpu'
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# -----------------------------------------------------------------------------
# data

iter_num = 0
best_val_loss = 1e9
cum_flops = 0.0      # cumulative training FLOPs, the x axis every comparison is made on
resume_stream = None
bios = None
meta_vocab_size = None

stage1 = None    # step 4: the index of the stand when the memory reads a precomputed stage 1 (set below)
batch_ev = {}

def mem_kw(split):
    """ the extra model arguments of the last batch of `split`: the stage-1 events of the index memory """
    return {'mem_events': batch_ev[split]} if stage1 is not None else {}

if dataset == 'bios':
    from data.bios.loader import BiosData, BiosStream, fixed_rows, fixed_rows_ev
    from eval.knowbits import BitsEvaluator, add_ratios, format_report
    bios_dir = bios_dir or os.path.join(data_root, 'bios', f"N{bios_n}_s{bios_seed}")
    if not os.path.exists(os.path.join(bios_dir, 'tokenizer.json')):
        raise SystemExit(
            f"no bioS dataset in {bios_dir}; build it first:\n"
            f"    python data/bios/prepare.py --N={bios_n} --seed={bios_seed} --out={bios_dir}")
    if os.path.exists(os.path.join(bios_dir, 'bios_ru.json')):
        # step 6 (the BIOS_RU notes (not in this repository)): a bioS-RU stand -- the wrapper's loader (EN / RU / BI people, questions on the fly)
        from data.bios_ru.stand import BiosRuData
        bios = BiosRuData(bios_dir, block_size=block_size)
    else:
        bios = BiosData(bios_dir, block_size=block_size, questions=questions)
    meta_vocab_size = bios.vocab_size
    # Step 4: the index memory reads stage 1 of the retrieval from the data -- events (row id, activation position) cut
    # with every row; the model only gathers rows (the INDEX notes (not in this repository), owner's note to section 1.2 of 08.10)
    stage1 = None
    if memory and mem_kind == 'index' and mem_index_column:     # else: stage 1 from the batch tokens, in the model
        from textindex import Index
        stage1 = Index.load(os.path.join(bios_dir, mem_index))
        _vr, _ver, _vep = fixed_rows_ev(bios, bios_seed, eval_iters * batch_size, stage1)
        val_rows = torch.from_numpy(_vr.astype(np.int64))
        val_ev = (torch.from_numpy(_ver), torch.from_numpy(_vep))
    else:
        val_rows = torch.from_numpy(fixed_rows(bios, bios_seed, eval_iters * batch_size)
                                    .astype(np.int64))
    train_stream = None  # created after the model, so that a resume can restore its state

    def get_batch(split, batch_idx=None):
        if split == 'val':
            rows = val_rows[batch_idx * batch_size:(batch_idx + 1) * batch_size]
            if stage1 is not None:
                batch_ev['val'] = tuple(v[batch_idx * batch_size:(batch_idx + 1) * batch_size].to(device)
                                        for v in val_ev)
        else:
            got = train_stream.next_rows_ev(batch_size) if stage1 is not None else train_stream.next_rows(batch_size)
            if got is None:
                return None, None       # every exposure has been spent
            if stage1 is not None:
                got, er, ep = got
                batch_ev['train'] = (torch.from_numpy(er).to(device, non_blocking=True),
                                     torch.from_numpy(ep).to(device, non_blocking=True))
            rows = torch.from_numpy(got.astype(np.int64))
        x, y = rows[:, :-1].contiguous(), rows[:, 1:].contiguous()
        if device_type == 'cuda':
            x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        else:
            x, y = x.to(device), y.to(device)
        return x, y
else:
    data_dir = os.path.join(data_root, dataset)
    val_offsets = None

    def get_batch(split, batch_idx=None):
        # recreate the memmap every batch to avoid a memory leak
        data = np.memmap(os.path.join(data_dir, f"{'train' if split == 'train' else 'val'}.bin"),
                         dtype=np.uint16, mode='r')
        if batch_idx is not None:
            # the val set must be the same batches in every run and at every eval
            global val_offsets
            if val_offsets is None:
                rng = np.random.default_rng(2718)
                val_offsets = rng.integers(0, len(data) - block_size, size=(eval_iters, batch_size))
            ix = torch.from_numpy(val_offsets[batch_idx].astype(np.int64))
        else:
            ix = torch.randint(len(data) - block_size, (batch_size,))
        x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix])
        if device_type == 'cuda':
            x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        else:
            x, y = x.to(device), y.to(device)
        return x, y

    # our own datasets (data/igsm/prepare.py) write meta.json; nanoGPT's write meta.pkl
    meta_json = os.path.join(data_dir, 'meta.json')
    meta_path = os.path.join(data_dir, 'meta.pkl')
    if os.path.exists(meta_json):
        with open(meta_json) as f:
            meta_vocab_size = json.load(f)['vocab_size']
        print(f"found vocab_size = {meta_vocab_size} (inside {meta_json})")
    elif os.path.exists(meta_path):
        with open(meta_path, 'rb') as f:
            meta_vocab_size = pickle.load(f)['vocab_size']
        print(f"found vocab_size = {meta_vocab_size} (inside {meta_path})")

# -----------------------------------------------------------------------------
# model

# R6' (01.10): the oracle name key needs the number of names of the stand to size its buffer
mem_name_count = len(bios.people) if ((mem_key == 'name' or mem_kind == 'person')
                                      and bios is not None) else 0
# step 4: the index of the stand (data/bios/index_build.py) -- its admitted keys are the memory's rows
mem_index_data = None
accum_frozen = None   # step 5: (rows,) bool, True on the old rows of the grown index -- their gradient is zeroed
if memory and mem_kind == 'index':
    import numpy as _np
    mem_index_data = _np.load(os.path.join(bios.dir, mem_index))
    print(f"index: {mem_index}, {len(mem_index_data['codes']):,} rows "
          f"(k_min {int(mem_index_data['k_min'])}, df_max {float(mem_index_data['df_max']):g})")
mem_index_rows = len(mem_index_data['codes']) if mem_index_data is not None else 0
mem_index_codes = 0   # step 6: codes of the alias table (0 -- one code per row)
mem_wk_tuples = 0     # step 6, r1: lexicon size in token tuples
mem_wk_words = 0      # step 6, r1: lexicon size in words
if mem_index_data is not None and 'code_row' in mem_index_data.files:      # step 6: the alias table -- rows < codes
    mem_index_codes = len(mem_index_data['codes'])
    mem_index_rows = int(mem_index_data['code_row'].max()) + 1
if mem_index_data is not None:
    assert (mem_key_rule == 'r1') == ('lex_hash' in mem_index_data.files), 'mem_key_rule and the index file disagree'
    if mem_key_rule == 'r1':
        mem_wk_tuples, mem_wk_words = len(mem_index_data['lex_hash']), int(mem_index_data['lex_words'])
model_args = dict(n_layer=n_layer, n_head=n_head, n_embd=n_embd, block_size=block_size,
                  bias=bias, vocab_size=None, dropout=dropout,
                  memory=memory, mem_params=mem_params, mem_dim=mem_dim,
                  mem_heads=mem_heads, mem_lr_mult=mem_lr_mult, mem_seed=mem_seed,
                  mem_layers=tuple(mem_layers), mem_ngrams=tuple(mem_ngrams),
                  mem_conv=mem_conv, mem_ref=mem_ref, mem_key=mem_key,
                  mem_name_count=mem_name_count, mem_kind=mem_kind, lmem_slots=lmem_slots,
                  lmem_dk=lmem_dk, lmem_dv=lmem_dv, lmem_topk=lmem_topk, lmem_tau=lmem_tau,
                  lmem_frozen_addr=lmem_frozen_addr,
                  act=act, loop_iters=loop_iters, mem_reread=mem_reread, mem_pass=mem_pass,
                  loop_loss=loop_loss, loop_style=loop_style,
                  mem_index_rows=mem_index_rows, mem_index_read=mem_index_read, mem_index_max=mem_index_max,
                  mem_index_recency=mem_index_recency, mem_key_rule=mem_key_rule, mem_index_codes=mem_index_codes,
                  mem_wk_tuples=mem_wk_tuples, mem_wk_words=mem_wk_words)
if init_from == 'scratch':
    print("Initializing a new model from scratch")
    if meta_vocab_size is None:
        print("defaulting to vocab_size of GPT-2 to 50304 (50257 rounded up for efficiency)")
    model_args['vocab_size'] = meta_vocab_size if meta_vocab_size is not None else 50304
    model = GPT(GPTConfig(**model_args))
    if mem_key == 'name' or mem_kind == 'person':
        model.memory.set_names(bios.name_ids)      # the oracle: name tokens of the stand
    if mem_kind == 'index':
        _ij = os.path.join(bios.dir, os.path.splitext(mem_index)[0] + '.json')
        _nc = (json.load(open(_ij)).get('candidates') or {}).get('mean_all') if os.path.exists(_ij) else None
        _re = None
        if mem_index_max:
            from textindex import form_classes, key_entity
            _f = _np.load(os.path.join(bios.dir, mem_index_form))
            _tc, _ = form_classes(bios.tok.vocab, _f['tot'], _f['start'], _f['pair_codes'], _f['pair_counts'])
            _re = key_entity(mem_index_data['codes'], _tc, bios.vocab_size)
            print(f"I-att-max: entity rows {int(_re.sum()):,} of {len(_re):,}")
        model.memory.set_index(mem_index_data['codes'], mem_index_data['row_class'], _nc, _re,
                               code_row=mem_index_data['code_row'] if mem_index_codes else None)
        if mem_key_rule == 'r1':
            model.memory.set_wordkeys(mem_index_data['kinds'], mem_index_data['lex_hash'], mem_index_data['lex_id'])
    if accum_from:
        from memory import accumulation_init
        _bp = os.path.join(out_root, accum_from) if out_root else accum_from
        _base = torch.load(os.path.join(_bp, 'ckpt.pt'), map_location='cpu', weights_only=False)
        # a key the base checkpoint predates is compared with its GPTConfig default (the base was built with it)
        from dataclasses import fields as _fields
        _dflt = {f.name: f.default for f in _fields(GPTConfig)}
        _diff = {k for k in model_args if k not in ('mem_index_rows', 'mem_seed')
                 and model_args[k] != _base['model_args'].get(k, _dflt.get(k))}
        assert not _diff, f'accum_from: the model differs from the base run in {sorted(_diff)}'
        accum_frozen = accumulation_init(model, _base['model'], mem_index_data['old_pos'])
        print(f"accumulation from {_bp} (iter {_base['iter_num']}): {int((~accum_frozen).sum()):,} new rows, "
              f"{int(accum_frozen.sum()):,} old rows " + ("-- ALL rows trainable (5b)" if accum_train_old else
              "frozen (5a)") + ", the rest of the model frozen")
        if accum_train_old:
            accum_frozen = None
        _base = None
elif init_from == 'resume':
    print(f"Resuming training from {out_dir}")
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    checkpoint_model_args = checkpoint['model_args']
    for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size',
              'memory', 'mem_params', 'mem_dim', 'mem_heads', 'mem_lr_mult', 'mem_seed',
              'mem_layers', 'mem_reread', 'loop_iters', 'loop_loss', 'loop_style',
              'mem_conv', 'mem_ref', 'mem_key', 'mem_name_count', 'mem_kind', 'lmem_slots',
              'lmem_dk', 'lmem_dv', 'lmem_topk', 'lmem_tau', 'lmem_frozen_addr', 'mem_pass',
              'mem_index_rows', 'mem_index_read', 'mem_index_max', 'mem_index_recency', 'mem_key_rule',
              'mem_index_codes', 'mem_wk_tuples', 'mem_wk_words']:
        if k in checkpoint_model_args:
            model_args[k] = checkpoint_model_args[k]
    model = GPT(GPTConfig(**model_args))
    state_dict = checkpoint['model']
    unwanted_prefix = '_orig_mod.'
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
    iter_num = checkpoint['iter_num']
    best_val_loss = checkpoint['best_val_loss']
    cum_flops = checkpoint.get('cum_flops', 0.0)
    resume_stream = checkpoint.get('stream')
else:
    raise SystemExit(f"init_from={init_from!r} is not supported in this fork")
if accum_from and init_from == 'resume':      # step 5, resumed: the freeze is not in the checkpoint
    from memory import accumulation_freeze
    accum_frozen = accumulation_freeze(model, mem_index_data['old_pos'])
    if accum_train_old:
        accum_frozen = None
model.to(device)
if accum_frozen is not None:
    accum_frozen = accum_frozen.to(device)

flops_per_token_now = flops_per_token(model)
counts = param_counts(model)

scaler = torch.amp.GradScaler(device_type, enabled=(dtype == 'float16'))
optimizer = model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), device_type)
if init_from == 'resume':
    # lr_mult берётся у свежесозданных групп, а не из чекпоинта: у прогонов, начатых до
    # 19.09, этого ключа в состоянии нет, и таблицы молча остались бы на множителе 1.0
    lr_mults = [g.get('lr_mult', 1.0) for g in optimizer.param_groups]
    optimizer.load_state_dict(checkpoint['optimizer'])
    for group, mult in zip(optimizer.param_groups, lr_mults):
        group['lr_mult'] = mult
checkpoint = None

# the data stream, resumed where the checkpoint left off
if dataset == 'bios':
    train_stream = BiosStream(bios, seed, exposures,
                              first_epoch=(resume_stream or {}).get('epoch', 0),
                              first_row=(resume_stream or {}).get('row', 0),
                              carry_in=(resume_stream or {}).get('carry'),
                              index=stage1,
                              column_dir=(os.path.join(bios.dir, mem_index_column)
                                          if stage1 is not None and mem_index_column else None))
    rows_per_epoch = train_stream.rows_per_epoch
    total_rows = rows_per_epoch * exposures
    if not max_iters:
        max_iters = total_rows // rows_per_iter
    # Биты и recall считаются на людях, о которых обучение НЕ задавало вопросов, если стенд
    # разделён (`bio_only.npy`, правка 18.09). Иначе канонический промпт спрашивает о том,
    # что модель видела в формате вопроса шесть тысяч раз, и ворота знания мерят не то
    # хранилище: у сида 3 recall по биографиям был 64.7 % при 96.7 % в вопросах.
    _bio_path = os.path.join(bios.dir, 'bio_only.npy')
    bits_people = np.load(_bio_path).tolist() if os.path.exists(_bio_path) else None
    if bits_people and hasattr(bios, 'lang'):
        # step 6: the estimator's data is the English view -- during training it is read on the bio-only people whose own
        # language is English (EN, BI); per-language recall at the end -- data/bios_ru/eval_ru.py
        bits_people = [i for i in bits_people if int(bios.lang[i]) != 1]
    if bits_people:
        print(f"bits: считаются на {len(bits_people)} людях без вопросов в обучении")
    bits_eval = BitsEvaluator(bios, device=device, subsample=bits_eval_persons,
                              population=bits_people)
if not max_iters:
    raise SystemExit("max_iters must be set for a memmap dataset")
if not lr_decay_iters:
    lr_decay_iters = max_iters
if not warmup_iters:
    warmup_iters = max(1, int(warmup_frac * max_iters))
if not min_lr:
    min_lr = learning_rate / 10
assert lr_schedule in ('cosine', 'wsd'), lr_schedule
decay_start = max(warmup_iters, int(lr_decay_iters * (1 - decay_frac)))

if compile:
    print("compiling the model... (takes a ~minute)")
    model = torch.compile(model)
if ddp:
    model = DDP(model, device_ids=[ddp_local_rank])
raw_model = model.module if ddp else model
raw_model = getattr(raw_model, '_orig_mod', raw_model)  # the estimator wants the eager model

# LoopLM logs every pass: L_1..L_T on train and on val (REVISION_2909 section 2). The
# columns exist only for such runs, so the CSVs of every earlier run keep their header and a
# resume of one of them still appends to the same file.
iter_cols = loop_loss == 'mean' and loop_iters > 1

@torch.no_grad()
def estimate_val_loss():
    """ Val loss on the fixed val set (the same rows in every run and at every eval).
    With per-pass logging, also the per-pass means L_1..L_T (else None). """
    model.eval()
    losses = torch.zeros(eval_iters)
    per_pass = torch.zeros(eval_iters, loop_iters) if iter_cols else None
    for k in range(eval_iters):
        X, Y = get_batch('val', batch_idx=k)
        with ctx:
            if iter_cols:
                _, loss, lt = model(X, Y, return_iter_losses=True, **mem_kw('val'))
                per_pass[k] = lt.float().cpu()
            else:
                _, loss = model(X, Y, **mem_kw('val'))
        losses[k] = loss.item()
    model.train()
    return losses.mean().item(), (per_pass.mean(0).tolist() if iter_cols else None)

# Step 3 (the STEP3 notes (not in this repository) section 1): the latent memory logs, at every eval, the use of its slots
# on val batches and its mean gate α on name / attribute-read / other positions of a fixed probe
# (biographies and questions of bio-only people, positions from the generator).
latent_log = None
latent_probe = None
# Phase 3.5 (the PHASE35 notes (not in this repository) section 2): the oracle memory of arms C, C′ logs the same, with rows
# for slots, plus ‖α·W_o m‖/‖h‖ by position type (only positions that have an address).
contrib_cols = memory and mem_kind in ('person', 'index')
# Step 4 (the INDEX notes (not in this repository) section 1.2): the index memory adds, at attribute-read positions, the number of
# candidates, the entropy of w (I-att) and the weight mass on the rows of the full name / other name
# n-grams / attribute values (classes of data/bios/index_build.CLASSES: 0 full name, 1-4 name parts,
# 5-9 values; for I-sum the share of candidates in that class).
index_cols = memory and mem_kind == 'index'
INDEX_COLS = ['ncand_attr', 'entropy_attr', 'mass_full_attr', 'mass_namepart_attr', 'mass_value_attr']
if memory and mem_kind in ('latent', 'fixedkey', 'person', 'index') and dataset == 'bios' and master_process:
    from eval import latent_probe as lp
    latent_probe = lp.build(bios, (bits_people or list(range(len(bios.people))))[:latent_probe_people])
    latent_log = CsvLogger(os.path.join(out_dir, 'latent.csv'),
                           ['iter', 'pass', 'slots_used', 'slot_entropy', 'slot_entropy_norm',
                            'alpha_name', 'alpha_attr', 'alpha_other']
                           + (['contrib_name', 'contrib_attr', 'contrib_other']
                              if contrib_cols else [])
                           + (INDEX_COLS if index_cols else []) + ['timestamp'])

@torch.no_grad()
def latent_eval():
    raw_model.eval()
    mem = raw_model.memory
    traces = []
    for k in range(latent_val_batches):
        X, _ = get_batch('val', batch_idx=k)
        mem.trace = []
        with ctx:
            raw_model(X, **mem_kw('val'))
        traces.extend({k: t[k] for k in ('it', 'idx', 'valid') if k in t} for t in mem.trace)
        mem.trace = None
    use = lp.slot_usage(traces, mem.slots)
    alpha = lp.alpha_by_type(raw_model, latent_probe, device, ctx=ctx)
    contrib = lp.alpha_by_type(raw_model, latent_probe, device, ctx=ctx, key='contrib') \
        if contrib_cols else {}
    idx_stats = {}
    if index_cols:
        groups = {'ncand_attr': ['n_cand'], 'mass_full_attr': ['mass_c0'],
                  'mass_namepart_attr': [f'mass_c{k}' for k in range(1, 5)],
                  'mass_value_attr': [f'mass_c{k}' for k in range(5, 10)]}
        if mem_key_rule == 'r1':
            # step 6: the classes of data/bios_ru/index_r1.py -- 0 names (every name n-gram), 3 / 4 values EN / RU; no part split
            groups.update({'mass_full_attr': ['mass_c0'], 'mass_namepart_attr': [], 'mass_value_attr': ['mass_c3', 'mass_c4']})
        n_cls = int(mem.row_class.max()) + 1
        groups = {c: [k for k in ks if not k.startswith('mass_c') or int(k[6:]) < n_cls] for c, ks in groups.items()}
        if mem_index_read == 'att':
            groups['entropy_attr'] = ['entropy']
        got = lp.alpha_by_type(raw_model, latent_probe, device, ctx=ctx,
                               key=[k for ks in groups.values() for k in ks])
        for col, keys in groups.items():
            for key in keys:
                for it_, d in got[key].items():
                    acc = idx_stats.setdefault(it_, {})
                    acc[col] = acc.get(col, 0.0) + d.get('attr', 0.0)
    raw_model.train()
    for it in sorted(use):
        a, c = alpha.get(it, {}), contrib.get(it, {})
        extra = {f'contrib_{k}': c.get(k, '') for k in ('name', 'attr', 'other')} \
            if contrib_cols else {}
        if index_cols:
            extra.update({k: idx_stats.get(it, {}).get(k, '') for k in INDEX_COLS})
        latent_log.log(iter=iter_num, **{'pass': it + 1}, slots_used=use[it]['used'],
                       slot_entropy=use[it]['entropy'],
                       slot_entropy_norm=use[it]['entropy_norm'],
                       alpha_name=a.get('name', ''), alpha_attr=a.get('attr', ''),
                       alpha_other=a.get('other', ''), timestamp=now(), **extra)
        print(f"  память, проход {it + 1}: слотов {100 * use[it]['used']:.1f} %, энтропия "
              f"{use[it]['entropy_norm']:.3f}·log N; α имя {a.get('name', 0):.3f}, "
              f"атрибут {a.get('attr', 0):.3f}, прочее {a.get('other', 0):.3f}"
              + (f"; ‖вклад‖/‖h‖ атрибут {c.get('attr', 0):.3f}" if contrib_cols else ''))

def pass_columns(prefix, values):
    """ {prefix_L1: .., prefix_LT: ..} for the CSV row; {} for runs without them. """
    if not iter_cols:
        return {}
    return {f'{prefix}_L{t + 1}': (v if v is not None else '') for t, v in
            enumerate(values if values is not None else [None] * loop_iters)}

def not_monotone(values):
    """ The spec expects L_1 > L_2 > ... > L_T. A violation is flagged, never fatal. """
    return any(b >= a for a, b in zip(values, values[1:]))

def get_lr(it):
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    if it > lr_decay_iters:
        return min_lr
    if lr_schedule == 'wsd':
        if it < decay_start:
            return learning_rate                      # the plateau
        ratio = (it - decay_start) / max(1, lr_decay_iters - decay_start)
        return learning_rate + ratio * (min_lr - learning_rate)   # linear to min_lr
    decay_ratio = (it - warmup_iters) / max(1, lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)

def git_hash():
    """ A copy of the code without .git (synced to another machine), so `git rev-parse` returns nothing
    there. The copy carries the hash into .git_hash; fall back to that file, and say so
    loudly if neither exists -- a run nobody can tie to a revision is not a result. """
    here = _ROOT       # the repo root (the script lives in executables/python/ since 10.10)
    try:
        h = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True,
                           cwd=here).stdout.strip()
        if h:
            return h
    except Exception:
        pass
    try:
        with open(os.path.join(here, '.git_hash')) as f:
            return f.read().strip() or 'unknown'
    except OSError:
        print("WARNING: no git hash for this run (no .git and no .git_hash file)")
        return 'unknown'

def now():
    """ Absolute local time per row: wall_time restarts with the process, and a stall that
    the loop never gets to report can still be located by correlating with dmesg. """
    return datetime.datetime.now().isoformat(timespec='seconds')

train_log = val_log = bits_file = None
if master_process:
    train_log = CsvLogger(os.path.join(out_dir, 'log.csv'),
                          ['iter', 'tokens', 'cum_flops', 'train_loss', 'lr', 'grad_norm',
                           'grad_norm_tables', 'clip_coef', 'tokens_per_sec', 'wall_time',
                           'timestamp'] + list(pass_columns('train', None)))
    val_log = CsvLogger(os.path.join(out_dir, 'val.csv'),
                        ['iter', 'tokens', 'cum_flops', 'val_loss', 'bits_per_person',
                         'R_total', 'acc_all', 'timestamp']
                        + list(pass_columns('val', None))
                        + (['L_not_monotone'] if iter_cols else []))
    bits_file = open(os.path.join(out_dir, 'bits.jsonl'), 'a')
    with open(os.path.join(out_dir, 'config.json'), 'w') as f:
        json.dump({'config': dict(config, mem_layers=list(model_args['mem_layers'])),
                   'git_hash': git_hash(),
                   'tokens_per_iter': tokens_per_iter, 'max_iters': max_iters,
                   'budget': budget_summary(raw_model),
                   'bios': None if bios is None else {
                       'dir': bios_dir, 'N': len(bios.people),
                       'vocab_size': bios.vocab_size,
                       'rows_per_epoch': rows_per_epoch,
                       'tokens_per_epoch': rows_per_epoch * block_size,
                       'exposures': exposures,
                       'bits_per_person': bios.meta['bits_per_person'],
                       'bits_per_name': bios.meta['bits_per_name']},
                   }, f, indent=2, default=str)

print(f"tokens per iteration: {tokens_per_iter:,}; max_iters {max_iters:,}; "
      f"warmup {warmup_iters}, lr {learning_rate} -> {min_lr}")
if dataset == 'bios':
    n_people = len(bios.people)
    target = n_people * (bios.meta['bits_per_person'] + bios.meta['bits_per_name'])
    print(f"bioS(N={n_people}) from {bios_dir}: vocab {bios.vocab_size}, "
          f"{rows_per_epoch * block_size / n_people:.1f} tokens per biography, "
          f"{exposures} exposures = {total_rows * block_size / 1e9:.3f}B tokens")
    print(f"knowledge in the dataset: {target/1e6:.2f} Mbit "
          f"({target / counts['total']:.2f} bits per parameter if stored in full)")
print_budget_summary(raw_model)

def run_bits_eval(full=False):
    """ The estimator of the DESIGN notes (not in this repository) section 2, on the eager fp32 model. """
    rep = bits_eval.evaluate(raw_model, indices=bits_eval.population if full else None)
    rep['bits_subset'] = 'bio_only' if bits_people else 'all'
    rep = add_ratios(rep, param_counts(raw_model))
    rep.update(iter=iter_num, tokens=iter_num * tokens_per_iter, cum_flops=cum_flops,
               full=full, timestamp=now())
    if master_process:
        bits_file.write(json.dumps(rep) + '\n')
        bits_file.flush()
        print(format_report(rep))
    return rep

# -----------------------------------------------------------------------------
# training loop

# Батч берётся на итерацию вперёд (строка ниже в цикле: «async prefetch while the GPU is
# busy»), поэтому позиция потока в момент сохранения чекпоинта уже сдвинута на этот батч.
# Записать её как есть значит при возобновлении ПРОПУСТИТЬ его: измерено 18.09 после сбоя
# питания -- возобновлённый прогон уходил на один батч вперёд и расходился с непрерывным по
# весам на 3.7e-2. В чекпоинт пишется позиция, отвечающая батчу, который сейчас в руках.
pending_stream = train_stream.state() if dataset == 'bios' else None
X, Y = get_batch('train')
t0 = time.time()
t_start = t0
local_iter_num = 0
running_mfu = -1.0
loss_min = float('inf')
diverge_from = None
grad_norm = -1.0
grad_norm_tables = -1.0
out_of_data = X is None
while not out_of_data:

    lr = get_lr(iter_num) if decay_lr else learning_rate
    # Множитель группы, а не голый lr. До 19.09 здесь стояло `param_group['lr'] = lr`, и эта
    # строка затирала lr x mem_lr_mult, который configure_optimizers выдаёт таблицам памяти
    # (Engram: их градиенты разрежены). Множитель не действовал ни в одном прогоне с памятью
    # -- ни в Фазе 1, которая целиком про таблицы, ни в калибровках и сетке Фазы 3. Найдено
    # 18.09, починено 19.09, после того как Фаза 3 закрылась: чинить раньше значило бы
    # сделать уже снятые руки несравнимыми с остальной сеткой.
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr * param_group.get('lr_mult', 1.0)

    if iter_num % eval_interval == 0 and master_process:
        val_loss, val_passes = estimate_val_loss()
        rep = run_bits_eval() if dataset == 'bios' else {}
        print(f"step {iter_num}: val loss {val_loss:.4f}, cum flops {cum_flops:.3e}")
        flag = {}
        if iter_cols:
            flag = {'L_not_monotone': int(not_monotone(val_passes))}
            print("  val L_t: " + " ".join(f"{v:.4f}" for v in val_passes)
                  + ("   !! L_t НЕ МОНОТОННА" if flag['L_not_monotone'] else ""))
        val_log.log(iter=iter_num, tokens=iter_num * tokens_per_iter, cum_flops=cum_flops,
                    val_loss=val_loss, bits_per_person=rep.get('bits_per_person', ''),
                    R_total=rep.get('R_total', ''), acc_all=rep.get('acc_all', ''),
                    timestamp=now(), **pass_columns('val', val_passes), **flag)
        if latent_log is not None:
            latent_eval()
        if val_loss < best_val_loss or always_save_checkpoint:
            best_val_loss = min(val_loss, best_val_loss)
            if iter_num > 0:
                checkpoint = {
                    'model': raw_model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'model_args': model_args,
                    'iter_num': iter_num,
                    'best_val_loss': best_val_loss,
                    'cum_flops': cum_flops,
                    'stream': pending_stream,
                    'config': config,
                }
                print(f"saving checkpoint to {out_dir}")
                torch.save(checkpoint, os.path.join(out_dir, 'ckpt.pt'))
                if (ckpt_every and iter_num % ckpt_every == 0) or iter_num in tuple(ckpt_at):
                    snap = os.path.join(out_dir, f'ckpt_iter{iter_num}.pt')
                    print(f"saving trajectory snapshot to {os.path.basename(snap)}")
                    # weights only: a snapshot is read by eval/igsm.py, which never resumes
                    # training, and the optimizer state triples the file for nothing
                    # atomically: a watcher (run_rv_m4.sh) evaluates the snapshot as soon as
                    # the file exists, so it must never see a half-written one
                    torch.save({'model': checkpoint['model'], 'model_args': model_args,
                                'iter_num': iter_num, 'cum_flops': cum_flops,
                                'config': config}, snap + '.tmp')
                    os.replace(snap + '.tmp', snap)
        # the eval and the checkpoint write must not land inside this iteration's dt, or
        # tokens_per_sec and MFU are wrong by an order of magnitude on every eval iteration
        t0 = time.time()
    if iter_num == 0 and eval_only:
        break

    for micro_step in range(gradient_accumulation_steps):
        if ddp:
            model.require_backward_grad_sync = (micro_step == gradient_accumulation_steps - 1)
        with ctx:
            if iter_cols:
                logits, loss, train_passes = model(X, Y, return_iter_losses=True, **mem_kw('train'))
            else:
                logits, loss = model(X, Y, **mem_kw('train'))
            loss = loss / gradient_accumulation_steps
        pending_stream = train_stream.state() if dataset == 'bios' else None
        X, Y = get_batch('train')   # async prefetch while the GPU is busy
        scaler.scale(loss).backward()
        if X is None:
            out_of_data = True
            break
    if accum_frozen is not None:     # step 5: the old rows never move (Adam with a zero gradient from the start: zero step)
        for p in raw_model.memory.table_parameters():
            if p.grad is not None:
                p.grad[accum_frozen] = 0
    clip_coef = 1.0
    if grad_clip != 0.0:
        scaler.unscale_(optimizer)
        # the tables get their own norm: their gradient is sparse and on a different scale,
        # so a single number would hide what the memory is actually doing
        if master_process and iter_num % log_interval == 0:
            grad_norm_tables = memory_grad_norm(raw_model)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip))
        clip_coef = min(1.0, grad_clip / (grad_norm + 1e-12))
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    cum_flops += flops_per_token_now * tokens_per_iter

    t1 = time.time()
    dt = t1 - t0
    t0 = t1
    if iter_num % log_interval == 0 and master_process:
        lossf = loss.item() * gradient_accumulation_steps
        if local_iter_num >= 5:
            mfu = raw_model.estimate_mfu(batch_size * gradient_accumulation_steps, dt)
            running_mfu = mfu if running_mfu == -1.0 else 0.9*running_mfu + 0.1*mfu
        print(f"iter {iter_num}: loss {lossf:.4f}, time {dt*1000:.2f}ms, "
              f"mfu {running_mfu*100:.2f}%, flops {cum_flops:.3e}")
        # Детектор разлёта (`diverge.py`): лосс выше 2x своего бегущего минимума
        # непрерывно 1000 итераций. Прогон гасится, помечается файлом, следующий сид
        # стартует. Правило узкое: оно ловит РАЗЛЁТ, а не нехватку ёмкости.
        loss_min, diverge_from, blew_up = diverge.update(lossf, loss_min, diverge_from,
                                                         iter_num)
        if blew_up:
            with open(os.path.join(out_dir, 'DIVERGED'), 'w') as f:
                f.write(f"iter {iter_num}: loss {lossf:.4f} > {diverge.DIVERGE_MULT}x "
                        f"running min {loss_min:.4f} for {diverge.DIVERGE_ITERS} iters\n")
            print(f"!! РАЗЛЁТ: лосс {lossf:.4f} держится выше минимума {loss_min:.4f} "
                  f"с итерации {diverge_from}; прогон гасится")
            raise SystemExit(3)
        train_log.log(iter=iter_num, tokens=(iter_num + 1) * tokens_per_iter,
                      cum_flops=cum_flops, train_loss=lossf, lr=lr,
                      grad_norm=grad_norm, grad_norm_tables=grad_norm_tables,
                      clip_coef=clip_coef,
                      tokens_per_sec=tokens_per_iter / dt, wall_time=t1 - t_start,
                      timestamp=now(),
                      **pass_columns('train', train_passes.float().tolist()
                                     if iter_cols else None))
    iter_num += 1
    local_iter_num += 1

    if max_iters and iter_num > max_iters:
        break

if master_process:
    if dataset == 'bios':
        print(f"finished at iter {iter_num} ({train_stream.state()}), "
              f"{cum_flops:.3e} cumulative FLOPs")
        val_loss, val_passes = estimate_val_loss()
        val_log.log(iter=iter_num, tokens=iter_num * tokens_per_iter, cum_flops=cum_flops,
                    val_loss=val_loss, bits_per_person='', R_total='', acc_all='',
                    timestamp=now(), **pass_columns('val', val_passes),
                    **({'L_not_monotone': int(not_monotone(val_passes))} if iter_cols else {}))
        rep = run_bits_eval(full=bits_eval_final_full)
    if dataset == 'bios' and not smoke:
        torch.save({'model': raw_model.state_dict(), 'model_args': model_args,
                    'iter_num': iter_num, 'best_val_loss': best_val_loss,
                    'cum_flops': cum_flops, 'config': config,
                    'stream': pending_stream,
                    # бюджет в экспозициях исчерпан (analysis/ckpt_state.py, 11.10)
                    'out_of_data': out_of_data,
                    # состояние Adam кладётся и в финальный чекпоинт: без него прогон,
                    # доведённый до max_iters, продолжить нельзя, а продлевать бюджет
                    # приходилось уже дважды. ~18 МБ на прогон при d=128.
                    'optimizer': optimizer.state_dict()},
                   os.path.join(out_dir, 'ckpt.pt'))
    if latent_log is not None:
        latent_eval()
    for logger in (train_log, val_log, latent_log):
        if logger is not None:
            logger.close()
    if bits_file is not None:
        bits_file.close()
if dataset == 'bios':
    train_stream.close()
if ddp:
    destroy_process_group()
