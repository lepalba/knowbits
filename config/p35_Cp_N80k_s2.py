# Фаза 3.5, рука C′ при N* = 80K (PHASE35 §2.1, зазор под префетч): та же память, что у C, но
# инъекция перед третьим проходом (mem_pass = 2, блок 0), T = 4 -- после инъекции два прохода, как у C.
exec(open('config/p3_common.py').read())

out_dir = 'out/p35_Cp_N80k_s2'

bios_n = 80000
max_iters = 110760

n_layer = 2
n_embd = 222
loop_iters = 4
loop_style = 'looplm'
loop_loss = 'mean'
memory = True
mem_kind = 'person'
mem_dim = 64
mem_layers = (0,)
mem_pass = 2
mem_lr_mult = 5.0
mem_seed = 1236
learning_rate = 1.5e-3
seed = 2
ckpt_every = 0
ckpt_at = (28000, 55500, 83000)  # снимки ¼ ½ ¾ бюджета (кратны eval_interval = 500)
