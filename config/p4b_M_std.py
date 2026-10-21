# Фаза 4b, рука M-std (§1.4): A-std 4b + memory layer как в 4a (R1, допуск 4b, окно 128, I-sum, гейт Engram, W_o, d_v = d, строки N(0, 0.02),
# lr 1e-2 постоянный, 8-битный Adam на хосте, задержка 0) — R1 как есть, без таблицы алиасов. Третьей рукой, по подтверждению.
exec(open('config/p4b_A_std.py').read())
out_dir = 'out/p4b_M_std'
mem_mode = 'bus'
mem_row_lr = 1e-2
mem_init_std = 0.02
mem_row_delay = 0
