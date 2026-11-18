# Фаза 4a, 2×2 по рецепту строк × d_v на M₀ (владелец 15.10, вечер, 6): клетка «рецепт bioS, d_v = 64» — строки N(0, 1), lr строк = 5 × lr backbone
# по его расписанию, d_v = 64 (W_g, W_o: 64 → d), остальное как шаг 0 (вторая сборка). Запуск — после M+G, по подтверждению.
exec(open('config/p4_step0b_M0.py').read())
out_dir = 'out/p4_step0b_M0_rB_d64'
mem_init_std = 1.0
mem_row_lr_mult = 5.0
mem_dim = 64
