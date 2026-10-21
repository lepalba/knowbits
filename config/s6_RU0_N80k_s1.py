# Шаг 6, рука RU-0 (the BIOS_RU notes (not in this repository) §2): стенд bioS-RU f = 0.00 (data/bios_ru/stand.py build --f 0.00 -> N80000_s1_ru00), индекс R1
# с df_max по языкам (data/bios_ru/index_r1.py --df-max-rule language), остальное — как у RU-25 s1 (config/s6_RU25_N80k_s1.py).
# Цепочка RU-0 -> RU-5 -> RU-25 s2 — решение владельца 11.10 08:29.
import os
exec(open('config/s6_RU25_N80k_s1.py').read())

out_dir = 'out/s6_RU0_N80k_s1'
bios_dir = os.path.join(os.environ.get('KNOWBITS_DATA_ROOT', 'data'), 'bios', 'N80000_s1_ru00')
