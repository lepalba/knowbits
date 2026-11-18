# Фаза 5b (владелец 16.11), рука M-lr-sqrt-1536: M-std-1536 стенда 4c (12 × 1536, W = 128, тот же индекс, строки bf16, таблица на хосте; seed 1, mem_seed 1235)
# с lr строки max(1e-2, 0.08 / √t) по её счётчику t 8-битного Adam (все строки), как M-lr-sqrt-960 / 512. Ожидания владельца — журнал 16.11 — not in this repository (A1 740–744), до конфига.
exec(open('config/p4_4c_M_1536.py').read())
out_dir = 'out/p4_5b_M_lr_sqrt_1536'
mem_row_lr_sqrt_a = 0.08
rows_save_adam = False             # владелец 16.11: rows.pt без состояний Adam
rows_save_t = True                 # row_t.npy — счётчик обновлений строк на конец
