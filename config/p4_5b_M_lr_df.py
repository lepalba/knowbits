# Фаза 5b (владелец 08.11), рука M-lr-df: M-std-960 (сид 1, mem_seed 1235) с lr строк по df — 3e-2 при df = df_text + df_bio <= 30 (классы E = 10 и 30),
# 1e-2 у остальных; всё прочее как у M-std. Ожидания владельца — журнал 08.11 — not in this repository, до конфигов.
exec(open('config/p4_M_std.py').read())
out_dir = 'out/p4_5b_M_lr_df'
mem_row_lr_df_max = 30
mem_row_lr_df = 3e-2
rows_save_adam = False             # 09.11, отклонение исполнителя (диск): rows.pt — только строки, без состояний Adam (как у сидов 2–3 фазы 5a)
