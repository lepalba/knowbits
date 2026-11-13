# Фаза 5b (владелец 11.11): стенд 4b до трёх сидов — M-std-al 4b, сид 3: конфиг сида 1 (p4b_M_std_al: индекс, алиасы) без изменений; seed / mem_seed как у M-std-960 s3.
# Хранение (правило владельца): rows.pt без состояний Adam, row_t.npy. Ожидания при n = 3 — журнал 11.11 — not in this repository.
exec(open('config/p4b_M_std_al.py').read())
out_dir = 'out/p4b_M_std_al_s3'
seed = 3
mem_seed = 1237
rows_save_adam = False
rows_save_t = True
