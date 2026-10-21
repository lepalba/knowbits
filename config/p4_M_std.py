# Фаза 4a, рука M-std (решение владельца 13.10): A-std + memory layer как у M (индекс R1, окно 128, I-sum, за шиной, задержка 0), чтение после
# первого слоя (mem_layers = (1,) в train_p4), d_v = d = 960; строки init N(0, 0.02^2), lr 1e-2 постоянный.
exec(open('config/p4_A_std.py').read())
out_dir = 'out/p4_M_std'
mem_mode = 'bus'
mem_row_lr = 1e-2
mem_init_std = 0.02
mem_row_delay = 0
