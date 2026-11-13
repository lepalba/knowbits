# Фаза 5b (владелец 10.11), рука M-adagrad: строки за шиной на разреженном AdaGrad (η = 0.08, ε = 1e-10, накопитель без затухания; memory_bus.AdaGradRows),
# ствол / W_o / гейт, допуск df — как у M-std-960 / M-lr-sqrt-960; rows.pt без состояний. Ожидания — журнал 10.11 — not in this repository (A1 694–706, 688–693), до конфига.
# Сид 1 (seed 1, mem_seed 1235).
exec(open('config/p4_M_std.py').read())
out_dir = 'out/p4_5b_M_adagrad_960'
mem_row_opt = 'adagrad'
mem_row_adagrad_lr = 0.08
mem_row_adagrad_eps = 1e-10
mem_row_adagrad_acc = '8bit'       # формат накопителя — по тесту тождества с fp32 на 200 шагах (вариант _f16 — fp16)
rows_save_adam = False
