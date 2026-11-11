# Фаза 5b (владелец 10.11), расписание √t на стенде пола: M₀ lowE (bioS, ствол 3⊗4 d = 384, строки — параметр на карте, сид 1, mem_seed 1235) с lr строки
# max(1e-2, a / √t), t — её собственный счётчик шагов с ненулевым градиентом (memory_bus.RowLrSqrt); a = 0.05. Ожидания владельца — журнал 10.11 — not in this repository (A1 663–670), до конфигов.
exec(open('config/p4_step0c_M0_lowE.py').read())
out_dir = 'out/p4_5b_M0_sqrt_a005'
mem_row_lr_sqrt_a = 0.05
