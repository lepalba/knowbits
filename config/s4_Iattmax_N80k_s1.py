# Шаг 4, рука I-att-max при 80K (the INDEX notes (not in this repository) §1.4): R3′ + память-индекс без оракула. Строки = допущенные ключи
# Отличие от I-att — только правило кандидатов (§1.4): сущностная n-грамма, вложенная в более длинную активную сущностную, — не кандидат.
# индекса стенда (n-граммы 1..3, допуск §1.1, data/bios/index_build.py -> index_s1.npz), d_v = 64. Мягкий выбор
# среди каузальных кандидатов: запрос W_q·RMSNorm(h) в конце прохода 1, инъекция перед проходом 2 (mem_pass=1,
# блок 0), T = 3. V и ключи K ~ N(0, 1), lr ×5, wd 0; гейт sign-sqrt; W_o = 0. Бюджет и стенд руки C.
exec(open('config/p3_common.py').read())

out_dir = 'out/s4_Iattmax_N80k_s1'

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
mem_index_read = 'att'
mem_index_max = True     # §1.4: кандидаты — только максимальные активные сущностные n-граммы (класс формы по form_s1.npz)
mem_index_column = ''   # стадия 1 — из токенов батча в модуле памяти; столбец — только если замер покажет > 10 % к шагу C
mem_dim = 64
mem_pass = 1
mem_layers = (0,)
mem_lr_mult = 5.0
mem_seed = 1235           # как у C s1
learning_rate = 1.5e-3
seed = 1
ckpt_every = 0
ckpt_at = (28000, 55500, 83000)  # снимки ¼ ½ ¾ бюджета, как у C
