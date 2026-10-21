# Контроль A-std-text (владелец 19.10; бэклог после (в′) 16.10): ствол и бюджет A-std из 4a (12 слоёв, d = 960, 4 096 шагов × 2^18), смесь mix_text — только
# FineWeb-Edu без bioS: текст 4a (750M) + val-срез 4a (тот же, проверка побайтно) + добор после val из того же sample-10BT, тот же токенизатор.
# Ожидание владельца: val ≤ 3.162 (ближе к M-std 3.137, чем к A-std 3.188). PopQA — запись.
exec(open('config/p4_A_std.py').read())
out_dir = 'out/p4_A_std_text'
mix_dir = 'phase4/mix_text'
eval_bios = False
max_steps = 4096
