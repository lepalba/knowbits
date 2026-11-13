# Фаза 5b (владелец 10.11), рука M-lr-sqrt-512: M-std-512 (стенд 4c, d = 512, строки bf16, допуск df; seed 1, mem_seed 1235) с lr строки max(1e-2, 0.08 / √t)
# по её счётчику t 8-битного Adam (все строки), как M-lr-sqrt-960. Ожидания владельца — журнал 10.11 — not in this repository (A1 688–693), до конфига.
exec(open('config/p4_4c_M_512.py').read())
out_dir = 'out/p4_5b_M_lr_sqrt_512'
mem_row_lr_sqrt_a = 0.08
rows_save_adam = False             # владелец 09.11: состояния Adam в rows.pt — только у сида 1 текущей фазы (5b — без них)
rows_save_t = True                 # владелец 11.11: у рук с 8-битным Adam — row_t.npy (счётчик обновлений строк на конец)
