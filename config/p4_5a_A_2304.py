# Фаза 5a (владелец 07.11), ствол 0.76B: A-std с шириной d = 2304 (12 слоёв, 36 голов × 64); остальное — как A-std-1536 (конфигурация и бюджет A-std 4a);
# activation checkpointing по блокам (карта). Ожидания владельца — записаны до вычислений (журнал — not in this repository).
exec(open('config/p4_A_std.py').read())
out_dir = 'out/p4_5a_A_2304'
n_embd, n_head = 2304, 36
act_ckpt = True
