# Фаза 5b (владелец 10.11), рука M-lr-sqrt-960: M-std-960 (сид 1, mem_seed 1235, допуск df) с lr строки max(1e-2, a / √t) по её счётчику t 8-битного Adam
# (все строки); a = 0.08 — выбирается по стенду пола (analysis/sqrt_select.py). Ожидания владельца — журнал 10.11 — not in this repository (A1 671–676), до конфига.
exec(open('config/p4_M_std.py').read())
out_dir = 'out/p4_5b_M_lr_sqrt_a008'
mem_row_lr_sqrt_a = 0.08
rows_save_adam = False             # владелец 09.11: состояния Adam в rows.pt — только у сида 1 текущей фазы
