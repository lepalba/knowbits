# phase 3 smoke: the whole path on bioS(1000) in under a minute -- questions in the stream,
# training, checkpoint, compose evaluator. It proves the plumbing, not the science: 30
# iterations cannot learn anything, and nothing here is ever reported as a result.
exec(open('config/p3_common.py').read())

out_dir = 'out/p3_smoke'

bios_n = 1000
max_iters = 30
batch_size = 8
gradient_accumulation_steps = 1
block_size = 256
n_layer = 2
eval_interval = 30
eval_iters = 4
bits_eval_persons = 100
bits_eval_final_full = False
ckpt_every = 0
compile = False
