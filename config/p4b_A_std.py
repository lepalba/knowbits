# Фаза 4b, рука A-std (the PHASE4B notes (not in this repository) §1.2, §2): backbone и бюджет A-std из 4a без изменений — 12 слоёв, d = 960, 15 голов, без петли;
# пакет 2^18, lr 6e-4 cosine, warmup 300, wd 0.1, bf16; стенд 4b — ≈ 1B токенов Википедии + QA, одна эпоха. Без памяти. В конце — только val
# (Википедия) и PopQA (eval_bios = False); κ-real — analysis/p4b_eval.py. Запуск — после M+G, по подтверждению.
exec(open('config/p4_A_std.py').read())
out_dir = 'out/p4b_A_std'
mix_dir = 'phase4b/mix'
tokenizer = 'phase4b/tokenizer_16k.json'
eval_bios = False
