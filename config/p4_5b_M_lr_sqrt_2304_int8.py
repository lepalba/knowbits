# Фаза 5b (владелец 16.11), рука M-lr-sqrt-2304-int8: M-std-2304-int8 сида 1 фазы 5a (d = 2304, строки int8 nearest на хосте, activation checkpointing;
# seed 1, mem_seed 1235) с lr строки max(1e-2, 0.08 / √t) по её счётчику t 8-битного Adam. Ожидания владельца — журнал 16.11 — not in this repository (A1 745–747), до конфига.
exec(open('config/p4_5a_M_2304_int8.py').read())
out_dir = 'out/p4_5b_M_lr_sqrt_2304_int8'
mem_row_lr_sqrt_a = 0.08
rows_save_adam = False
rows_save_t = True
