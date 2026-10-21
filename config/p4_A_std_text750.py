# Контроль A-std-text-750 (владелец 20.10; бэклог 19.10): ствол и бюджет A-std 4a (4 096 шагов × 2^18), смесь mix_text750 — только текст 4a (750M токенов
# FineWeb-Edu, без bioS), ≈ 1.4 эпохи (wrap_epochs: тот же порядок каждую эпоху); val — срез 4a (побайтно). Ожидание владельца: val между 3.137 и 3.188.
exec(open('config/p4_A_std.py').read())
out_dir = 'out/p4_A_std_text750'
mix_dir = 'phase4/mix_text750'
eval_bios = False
max_steps = 4096
wrap_epochs = True
