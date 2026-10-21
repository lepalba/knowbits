# Фаза 3.5, §1 (the PHASE35 notes (not in this repository)): калибровка recall(N) -- R3′ как есть (LoopLM 2⊗3, d = 222,
# lr 1.5e-3, оптимизатор ревизии, config/rv_R3p_s1_lr1.5e-3.py), без памяти, bioS(N = 20K),
# E = 1000 экспозиций на биографию (канон Allen-Zhu): max_iters выводится из экспозиций, а не
# закреплён, как в p3_common (там 27 690 итераций = ~3 640 экспозиций на 20K). Сид 1; при N = N*
# этот прогон -- первый сид руки A (§3).
exec(open('config/p3_common.py').read())

out_dir = 'out/p35_cal_N20k_s1'

bios_n = 20000
max_iters = 0
exposures = 1000

n_layer = 2
n_embd = 222
memory = False
loop_iters = 3
loop_style = 'looplm'
loop_loss = 'mean'
learning_rate = 1.5e-3
seed = 1
ckpt_every = 2000
