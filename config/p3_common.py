# Settings shared by every phase-3 run (the PHASE3 notes (not in this repository)). Each run config starts with
#     exec(open('config/p3_common.py').read())
# and then overrides only depth, loop and memory.
#
# The stand is bioS(N) plus questions on composing two facts, mixed into the same stream
# (data/bios/compose.py). Width stays at d=128 for the same reason as in phase 1: the
# embedding table is itself a 1-gram memory, and moving d would move a second memory along
# with the backbone.
#
# N moved 100000 -> 20000 on 17.09 (the PHASE3 notes (not in this repository), "Правки стенда"). The first calibration
# put the dense reference at 8.99 bits per person out of the ~57 the stand carries, and its
# single-fact recall by the canonical prompts was 0.6-5.0 %: the model was not holding the
# facts the composition question asks it to compose. bioS(100K) is kept on disk as the SECOND
# stand -- there the dense net cannot hold the facts and memory has to rescue composition,
# which is a question about memory, not about the loop.
#
# Note on exposures: max_iters below is pinned, so the smaller corpus buys MORE passes, not
# fewer -- about 3750 exposures per biography instead of 750. That is deliberate. The gate
# closed on facts, and exposures are what facts need; if it closes on saturation instead
# (composition κ above 0.90), the knob to turn is max_iters, not N.

dataset = 'bios'
bios_n = 20000
bios_seed = 1
block_size = 512
batch_size = 64
gradient_accumulation_steps = 8   # 64 * 512 * 8 = 262144 tokens per iteration

# Equal step count is the condition of comparison with phase 1 (the PHASE3 notes (not in this repository), "Бюджет"):
# 27 690 iterations of 0.25M tokens. It is pinned here rather than derived from `exposures`
# because the corpus is ~33% larger now -- questions take about a quarter of the tokens --
# and the same `exposures` would silently buy a third more steps.
max_iters = 27690
exposures = 100000                # large: the stream is cut by max_iters, not by epochs

learning_rate = 3e-3
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0
decay_lr = True
warmup_frac = 0.02

n_embd = 128
n_head = 2
bias = False
dropout = 0.0

memory = False
mem_params = 0
mem_dim = 64
mem_heads = 4
mem_ngrams = (2, 3)
mem_lr_mult = 5.0
mem_seed = 1234
mem_layers = (1,)

loop_iters = 1

eval_interval = 500
eval_iters = 40
log_interval = 10
bits_eval_persons = 2000
bits_eval_final_full = True
always_save_checkpoint = True
ckpt_every = 2000                 # trajectory snapshots: 13 per run, weights only

device = 'cuda'
dtype = 'bfloat16'
compile = True
seed = 1
