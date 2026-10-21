# Фаза 3.5, рука A при N* = 80K (решение владельца 04.10): R3′ без памяти, E фазы 3 (110 760 итераций).
# Сид 1 руки A -- прогон калибровки p35_cal36_N80k_s1 (тот же конфиг); здесь добор.
exec(open('config/p3_common.py').read())

out_dir = 'out/p35_A_N80k_s3'

bios_n = 80000
max_iters = 110760

n_layer = 2
n_embd = 222
memory = False
loop_iters = 3
loop_style = 'looplm'
loop_loss = 'mean'
learning_rate = 1.5e-3
seed = 3
ckpt_every = 0
ckpt_at = (28000, 55500, 83000)  # снимки ¼ ½ ¾ бюджета (кратны eval_interval = 500)
