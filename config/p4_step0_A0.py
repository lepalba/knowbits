# Фаза 4a, шаг 0 (the PHASE4 notes (not in this repository) §3 с поправкой владельца 11.10 10:05): bioS без текста, классы E 10 / 30 / 100 / 300 — 100K / 20K / 5K /
# 2K людей (stand_0, mix_0), backbone 3⊗4, d = 384, 6 голов; пакет 2^18, ≈ 1 040 шагов (вся эпоха mix_0), warmup 3 %, lr 1.5e-3 (владелец),
# wd 0.1, bf16. Рука A0 — без памяти. Запуск — по подтверждению владельца после отчёта RU-5.
out_dir = 'out/p4_step0_A0'
mix_dir = 'phase4/mix_0'
tokenizer = 'phase4/tokenizer_16k.json'
n_layer, loop_iters, n_embd, n_head = 3, 4, 384, 6
learning_rate = 1.5e-3
warmup_frac = 0.03
micro_batch = 16          # 32 -> OOM на первом шаге (12.10 07:42); 16 x 1024, accum 16 — решение владельца 12.10
mem_mode = 'none'
n_eval_pairs = 5000
stop_ma_rule = True       # правило остановки шага 0 по train loss (владелец 11.10): скользящее 20 шагов > минимума + 0.3 нат 50 шагов подряд
