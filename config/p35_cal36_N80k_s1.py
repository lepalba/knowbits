# Фаза 3.5, §1, калибровка recall(N) при E фазы 3 (решение владельца 03.10, вторая редакция): R3′ как
# есть (LoopLM 2⊗3, d = 222, lr 1.5e-3), без памяти, bioS(N = 80K). Итерации ∝ N от 27 690 при 20K
# (как p3_common), т.е. ≈ 3 610 экспозиций на биографию, как у R3′ ×3 ревизии -- точка 20K калибровки
# и есть R3′ ×3. Первая редакция (E = 1000, config/p35_cal_N*k_s1.py) остановлена после 40K: при
# E = 1000 контур извлечения не выучивается. Сид 1; при N = N* этот прогон -- первый сид руки A.
exec(open('config/p3_common.py').read())

out_dir = 'out/p35_cal36_N80k_s1'

bios_n = 80000
max_iters = 110760               # 27 690 × N / 20K; exposures из p3_common (100 000) не режут поток

n_layer = 2
n_embd = 222
memory = False
loop_iters = 3
loop_style = 'looplm'
loop_loss = 'mean'
learning_rate = 1.5e-3
seed = 1
ckpt_every = 2000
