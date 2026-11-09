# Фаза 5a (владелец 07.11), ствол 0.76B: M-std с шириной d = 2304 (12 слоёв, 36 голов × 64; d_v = d); индекс и рецепт строк как у M-std-1536; строки на хосте
# в int8 (nearest; rows.pt — int8 с масштабами); activation checkpointing по блокам. Ожидания владельца — записаны до вычислений (журнал — not in this repository).
exec(open('config/p4_M_std.py').read())
out_dir = 'out/p4_5a_M_2304_int8'
n_embd, n_head = 2304, 36
mem_rows_int8 = 'nearest'
act_ckpt = True
