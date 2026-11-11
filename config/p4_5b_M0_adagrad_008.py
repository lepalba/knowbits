# Фаза 5b (владелец 10.11), строки на разреженном AdaGrad, стенд пола: M₀ lowE (bioS, ствол 3⊗4 d = 384, строки — параметр на карте, сид 1, mem_seed 1235); таблица строк —
# в своём torch.optim.Adagrad (η = 0.08, без затухания, накопитель с 0, eps 1e-10), ствол, W_o, гейт — AdamW, как раньше (memory_bus.split_table_adagrad).
# Ожидание владельца — журнал 10.11 — not in this repository (A1 681), до конфига.
exec(open('config/p4_step0c_M0_lowE.py').read())
out_dir = 'out/p4_5b_M0_adagrad_008'
mem_row_opt = 'adagrad'
mem_row_adagrad_lr = 0.08
