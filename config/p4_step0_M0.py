# Фаза 4a, шаг 0, рука M0: A0 + memory layer (I-sum, R1, хешированные ключи; индекс mix_0: k_min 2, df_max 0.02), чтение после блока 1
# первого прохода, гейт sign-sqrt, W_o = 0, d_v = d = 384; строки — параметр на карте, Adam (беты backbone), lr 1e-2 постоянный, wd 0,
# init N(0, 0.02^2) (владелец 11.10). Запуск — по подтверждению.
exec(open('config/p4_step0_A0.py').read())
out_dir = 'out/p4_step0_M0'
mem_mode = 'param'
mem_row_lr = 1e-2
mem_init_std = 0.02
