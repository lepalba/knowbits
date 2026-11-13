# Фаза 5b (владелец 11.11), рука M-lr-sqrt-512, сид 2: конфиг сида 1 (p4_5b_M_lr_sqrt_512: a = 0.08, все строки, допуск df, rows.pt без Adam, row_t.npy) без изменений;
# seed и mem_seed — как у M-std-512 s2 (p4_4c_M_512_s2). Ожидания владельца при n = 3 — журнал 11.11 — not in this repository (A1 716–725), до конфига.
exec(open('config/p4_5b_M_lr_sqrt_512.py').read())
out_dir = 'out/p4_5b_M_lr_sqrt_512_s2'
seed = 2
mem_seed = 1236
