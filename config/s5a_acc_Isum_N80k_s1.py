# Шаг 5a, накопление (the INDEX notes (not in this repository) §5; варианты 5a/5b — решение владельца 10.10) на чекпойнте I-sum s1 (out/s4_Isum_N80k_s1): 20K новых людей того же мира
# (data/bios/accum_stand.py --keep-old-names: build_world(1), sample_people(·, 20000, seed 2) без отбора — 9 полных омонимов
# людей стенда 80K; все bio-only),
# индекс вырос тем же допуском (data/bios/index_grow.py -> index_acc_s1.npz: df старого + нового потоков, k_min 2,
# df_max 0.02, правило формы по form_s1.npz). Заморожено всё, кроме строк; старые строки получают нулевой градиент;
# новые строки — N(0, 1) из mem_seed, lr ×5, wd 0. Поток — только биографии новых людей, E = 3600 экспозиций
# (max_iters выводится из потока), расписание как у прогонов шага 4: прогрев 2 %, косинус до lr/10.
import os
exec(open('config/p3_common.py').read())

out_dir = 'out/s5a_acc_Isum_N80k_s1'
accum_from = 'out/s4_Isum_N80k_s1'

bios_n = 20000
bios_dir = os.path.join(os.environ.get('KNOWBITS_DATA_ROOT', 'data'), 'bios', 'N80000_s1_acc20k_p2h')  # стенд с 9 омонимами (владелец 10.10)
exposures = 3600
max_iters = 0

n_layer = 2
n_embd = 222
loop_iters = 3
loop_style = 'looplm'
loop_loss = 'mean'
memory = True
mem_kind = 'index'
mem_index = 'index_acc_s1.npz'
mem_index_read = 'sum'
mem_index_column = ''
mem_dim = 64
mem_pass = 0
mem_layers = (1,)
mem_lr_mult = 5.0
mem_seed = 1335           # init новых строк (старые и всё прочее — из чекпойнта I-sum s1)
learning_rate = 1.5e-3
seed = 1
ckpt_every = 0
ckpt_at = ()
