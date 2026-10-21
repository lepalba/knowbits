# Шаг 6, рука RU-25 (the BIOS_RU notes (not in this repository) §2): стенд bioS-RU f = 0.25 (data/bios_ru/stand.py; EN / RU / BI 0.375 / 0.375 / 0.25,
# стратифицировано по QA / bio-only), ключи R1 (the KEYS notes (not in this repository): n-граммы слов, data/bios_ru/index_r1.py -> index_r1_s1.npz) с
# оракульной таблицей алиасов §1.5, чтение I-sum шага 4 без изменений (§1.6): сумма кандидатов после блока 1 первого прохода,
# R3′ (2⊗3, d = 222, lr 1.5e-3), T = 3, d_v = 64, V ~ N(0, 1), lr ×5, wd 0, гейт Engram, W_o = 0. E = 3600 экспозиций
# (max_iters выводится из потока: биографии bioS-RU длиннее, бюджет шагов растёт — см. журнал). Запуск — по подтверждению.
import os
exec(open('config/s4_Isum_N80k_s1.py').read())

out_dir = 'out/s6_RU25_N80k_s1'
bios_dir = os.path.join(os.environ.get('KNOWBITS_DATA_ROOT', 'data'), 'bios', 'N80000_s1_ru25')
exposures = 3600
max_iters = 0
mem_index = 'index_r1_s1.npz'
mem_key_rule = 'r1'
ckpt_at = ()
