# Фаза 3.5, рука B при N* = 80K (PHASE35 §3): dense-контроль «просто больше параметров» -- LoopLM 2⊗3
# без памяти, d = 512: backbone 6 294 016 ≈ backbone A 1 183 926 + память C 5 120 000. lr и n_head --
# как у R3′ (1.5e-3, 2 головы): свип не предусмотрен спекой. Сначала один сид (решение владельца 04.10).
exec(open('config/p3_common.py').read())

out_dir = 'out/p35_B_N80k_s1'

bios_n = 80000
max_iters = 110760

n_layer = 2
n_embd = 512
memory = False
loop_iters = 3
loop_style = 'looplm'
loop_loss = 'mean'
learning_rate = 1.5e-3
seed = 1
ckpt_every = 0
ckpt_at = (28000, 55500, 83000)  # снимки ¼ ½ ¾ бюджета (кратны eval_interval = 500)
