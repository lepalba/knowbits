# Фаза 5b (владелец 09.11), рука M-lr-bio-960: M-std-960 (сид 1, mem_seed 1235) с lr строк 3e-2 только у строк сущностей — df_bio > 0 и df = df_text + df_bio <= 30
# (классы E = 10 и 30); 1e-2 у всех остальных, включая текстовые; всё прочее как у M-std. Ожидания владельца — журнал 09.11 — not in this repository (A1 648–653), до конфига.
exec(open('config/p4_M_std.py').read())
out_dir = 'out/p4_5b_M_lr_bio'
mem_row_lr_df_max = 30
mem_row_lr_df = 3e-2
mem_row_lr_df_bio = True
rows_save_adam = False             # владелец 09.11: состояния Adam в rows.pt — только у сида 1 текущей фазы
