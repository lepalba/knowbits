# Фаза 4a, рука M: A + memory layer с индексом R1 (mix_4a: k_text по таблице допуска под ≤ 6M строк), I-sum после блока 1 первого
# прохода, гейт sign-sqrt, W_o = 0, d_v = d = 1856; таблица за шиной (memory_bus: bf16 + 8-битный Adam на хосте), строки init N(0, 0.02^2),
# lr 1e-2 постоянный, wd 0; обновление строк — по решению владельца после замера (mem_row_delay). По подтверждению.
exec(open('config/p4_A.py').read())
out_dir = 'out/p4_M'
mem_mode = 'bus'
mem_row_lr = 1e-2
mem_init_std = 0.02
mem_row_delay = 0
