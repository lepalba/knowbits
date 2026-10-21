# Фаза 4a, рука M-std s2 (решение владельца 14.10): M-std с новым seed обучения (seed 2, mem_seed 1236 — как M s2); стенд и поток — те же.
# Пороги ворот — по A-std s2 (E = 10: κ_A-std s2(10) + 25; E = 30 — запись без ворот, как у M-std).
exec(open('config/p4_M_std.py').read())
out_dir = 'out/p4_M_std_s2'
seed = 2
mem_seed = 1236
