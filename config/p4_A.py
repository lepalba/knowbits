# Фаза 4a, рука A (the PHASE4 notes (not in this repository) §1.2, §2): backbone 3⊗4, d = 1856, 29 голов по 64, контекст 1024, словарь 16K, эмбеддинги привязаны;
# пакет 2^18, lr 6e-4 cosine, warmup 300 шагов, wd 0.1, bf16, flash; mix_4a — одна эпоха (4 096 шагов). Без памяти. По подтверждению.
out_dir = 'out/p4_A'
mix_dir = 'phase4/mix_4a'
tokenizer = 'phase4/tokenizer_16k.json'
n_layer, loop_iters, n_embd, n_head = 3, 4, 1856, 29
learning_rate = 6e-4
warmup_steps = 300
micro_batch = 8           # по замеру 11.10 (phase4_timing2, p4_bus --micro 8): 16 -> OOM (смоук 12.10 11:47); 8 x 1024, accum 32, пакет 2^18
mem_mode = 'none'
eval_every = 250
