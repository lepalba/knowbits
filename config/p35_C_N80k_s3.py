# Фаза 3.5, рука C при N* = 80K (PHASE35 §2.1): R3′ + оракульная память, одна строка на человека
# (id из генератора), d_v = 64 -> 5.12M параметров таблицы; чтение один раз, между блоками 1 и 2
# первого прохода (как R6′), T = 3. V ~ N(0, 1), lr ×5, wd 0; гейт sign-sqrt; W_o = 0.
exec(open('config/p3_common.py').read())

out_dir = 'out/p35_C_N80k_s3'

bios_n = 80000
max_iters = 110760

n_layer = 2
n_embd = 222
loop_iters = 3
loop_style = 'looplm'
loop_loss = 'mean'
memory = True
mem_kind = 'person'
mem_dim = 64
mem_layers = (1,)
mem_lr_mult = 5.0
mem_seed = 1237           # строки таблицы -- свои у каждого сида
learning_rate = 1.5e-3
seed = 3
ckpt_every = 0
ckpt_at = (28000, 55500, 83000)  # снимки ¼ ½ ¾ бюджета (кратны eval_interval = 500)
