# Фаза 5b (владелец 11.11), рука M-rec-wiki-oracle, вариант √t: стенд 4b, M-std-al + оракульный допуск (как p4b_M_rec_wiki_oracle_ada); строки — 8-битный Adam
# с расписанием lr(t) = max(1e-2, 0.08 / √t) по счётчику строки (ветка руки на 512 «сиды AdaGrad не запущены»); row_t.npy — счётчик строк на конец. Сид 1.
exec(open('config/p4b_M_std_al.py').read())
out_dir = 'out/p4b_M_rec_wiki_oracle_sqrt'
mem_index = 'index_r1_oracle.npz'
mem_alias = 'index_alias_oracle.npz'
mem_row_lr_sqrt_a = 0.08
rows_save_adam = False
rows_save_t = True
