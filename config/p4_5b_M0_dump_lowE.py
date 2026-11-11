# Фаза 5b (владелец 08.11), рука M₀-dump-lowE (стенд пола, Рис. R5): M₀ на стенде lowE (p4_step0c_M0_lowE: ствол 3⊗4, d = 384, строки — параметр на карте, рецепт 4a);
# строки полного имени инициализированы дампом с замороженного A₀ того же стенда (analysis/dump_rows.py, out/p4_step0c_A0_lowE; норма 3 × 0.02 × √384); затем обычный рецепт.
# Ожидания владельца — журнал 08.11 — not in this repository, до конфигов.
exec(open('config/p4_step0c_M0_lowE.py').read())
out_dir = 'out/p4_5b_M0_dump_lowE'
mem_init_rows = 'phase4/mix_lowE/dump_rows_A0_lowE.npz'
