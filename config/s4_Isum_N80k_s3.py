# Шаг 4, рука I-sum при 80K (the INDEX notes (not in this repository) §1.2): R3′ + память-индекс без оракула. Строки = допущенные ключи
# индекса стенда (n-граммы 1..3, допуск §1.1, data/bios/index_build.py -> index_s1.npz), d_v = 64. Выбора
# не делается: m_t = сумма строк всех каузальных кандидатов, чтение после блока 1 первого прохода (как C), T = 3.
# V ~ N(0, 1), lr ×5, wd 0; гейт sign-sqrt; W_o = 0. Бюджет и стенд руки C.
exec(open('config/p3_common.py').read())

out_dir = 'out/s4_Isum_N80k_s3'

bios_n = 80000
max_iters = 110760

n_layer = 2
n_embd = 222
loop_iters = 3
loop_style = 'looplm'
loop_loss = 'mean'
memory = True
mem_kind = 'index'
mem_index = 'index_s1.npz'
mem_index_read = 'sum'
mem_index_column = ''   # стадия 1 — из токенов батча в модуле памяти; столбец — только если замер покажет > 10 % к шагу C
mem_dim = 64
mem_pass = 0
mem_layers = (1,)
mem_lr_mult = 5.0
mem_seed = 1237           # строки таблицы — свои у каждого сида (как у C)
learning_rate = 1.5e-3
seed = 3
ckpt_every = 0
ckpt_at = (28000, 55500, 83000)  # снимки ¼ ½ ¾ бюджета, как у C
