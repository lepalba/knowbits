# Фаза 5b (владелец 10.11), рука M-lr-sqrt-960, сид 3: конфиг сида 1 (p4_5b_M_lr_sqrt_a008: a = 0.08, все строки, допуск df, rows.pt без Adam) без изменений;
# seed и mem_seed — как у M-std-960 s3 (p4_M_std_s3). Ожидания владельца при n = 3 — журнал 10.11 — not in this repository (A1 682–687), до конфига.
exec(open('config/p4_5b_M_lr_sqrt_a008.py').read())
out_dir = 'out/p4_5b_M_lr_sqrt_a008_s3'
seed = 3
mem_seed = 1237
