# Таб. B5 — ствол и обучение по стендам (приложение B, «Backbone and training configuration»); из записей прогонов

| стенд | слои | d | головы | параметры | контекст | словарь | токенов / шаг | шагов | пиковый lr | прогрев, шагов | расписание | wd | точность | оптимизатор | clip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bioS 40K | 2 $\times$ 3 | 222 | 2 | 1.18M | 512 | 8\,192 | 262\,144 | 55\,380 | 1.5e-3 | 1\,107 | cosine to 0 | 0.1 | bf16 | AdamW (0.9, 0.95) | 1.0 |
| bioS 80K | 2 $\times$ 3 | 222 | 2 | 1.18M | 512 | 8\,192 | 262\,144 | 110\,760 | 1.5e-3 | 2\,215 | cosine to 0 | 0.1 | bf16 | AdamW (0.9, 0.95) | 1.0 |
| bioS 80K wide | 2 $\times$ 3 | 512 | 2 | 6.29M | 512 | 8\,192 | 262\,144 | 110\,760 | 1.5e-3 | 2\,215 | cosine to 0 | 0.1 | bf16 | AdamW (0.9, 0.95) | 1.0 |
| bioS 20K, App.~\ref{app:loop} | 6 | 128 | 2 | 1.18M | 512 | 8\,192 | 262\,144 | 27\,690 | 3e-3 | 553 | cosine to 0 | 0.1 | bf16 | AdamW (0.9, 0.95) | 1.0 |
| bioS 20K, App.~\ref{app:loop} | 3 | 182 | 2 | 1.19M | 512 | 8\,192 | 262\,144 | 27\,690 | 3e-3 | 553 | cosine to 0 | 0.1 | bf16 | AdamW (0.9, 0.95) | 1.0 |
| bioS 20K, App.~\ref{app:loop} | 2 $\times$ 3 | 222 | 2 | 1.18M | 512 | 8\,192 | 262\,144 | 27\,690 | 1.5e-3 | 553 | cosine to 0 | 0.1 | bf16 | AdamW (0.9, 0.95) | 1.0 |
| pre-check | 3 $\times$ 4 | 384 | 6 | 5.31M | 1\,024 | 16\,384 | 32\,768 | 8\,320 | 1.5e-3 | 249 | cosine to 0.1$\times$ | 0.1 | bf16 | AdamW (0.9, 0.95) | 1.0 |
| pre-check, low $E$ | 3 $\times$ 4 | 384 | 6 | 5.31M | 1\,024 | 16\,384 | 32\,768 | 8\,660 | 1.5e-3 | 259 | cosine to 0.1$\times$ | 0.1 | bf16 | AdamW (0.9, 0.95) | 1.0 |
| text 38M | 12 | 512 | 8 | 38M | 1\,024 | 16\,384 | 262\,144 | 4\,096 | 6e-4 | 300 | cosine to 0.1$\times$ | 0.1 | bf16 | AdamW (0.9, 0.95) | 1.0 |
| text 133M | 12 | 960 | 15 | 133M | 1\,024 | 16\,384 | 262\,144 | 4\,096 | 6e-4 | 300 | cosine to 0.1$\times$ | 0.1 | bf16 | AdamW (0.9, 0.95) | 1.0 |
| text 340M | 12 | 1536 | 24 | 340M | 1\,024 | 16\,384 | 262\,144 | 4\,096 | 6e-4 | 300 | cosine to 0.1$\times$ | 0.1 | bf16 | AdamW (0.9, 0.95) | 1.0 |
| text 760M | 12 | 2304 | 36 | 764M | 1\,024 | 16\,384 | 262\,144 | 4\,096 | 6e-4 | 300 | cosine to 0.1$\times$ | 0.1 | bf16 | AdamW (0.9, 0.95) | 1.0 |
| text looped | 3 $\times$ 4 | 1856 | 29 | 124M | 1\,024 | 16\,384 | 262\,144 | 4\,096 | 6e-4 | 300 | cosine to 0.1$\times$ | 0.1 | bf16 | AdamW (0.9, 0.95) | 1.0 |
| text MoE | 12 | 512 | 8 | 340M (38M active) | 1\,024 | 16\,384 | 262\,144 | 4\,096 | 6e-4 | 300 | cosine to 0.1$\times$ | 0.1 | bf16 | AdamW (0.9, 0.95) | 1.0 |
| text MoE + shared | 12 | 512 | 8 | 365M (63M active) | 1\,024 | 16\,384 | 262\,144 | 4\,096 | 6e-4 | 300 | cosine to 0.1$\times$ | 0.1 | bf16 | AdamW (0.9, 0.95) | 1.0 |
| Wikipedia 133M | 12 | 960 | 15 | 133M | 1\,024 | 16\,384 | 262\,144 | 3\,940 | 6e-4 | 300 | cosine to 0.1$\times$ | 0.1 | bf16 | AdamW (0.9, 0.95) | 1.0 |

**Строки памяти:**

| стенд | d_v | инициализация | шаг | оптимизатор | руки |
|---|---|---|---|---|---|
| bioS 80K | 64 | $\mathcal{N}(0, 1)$ | 5$\times$ backbone lr | Adam, device | p35_C_N80k_s1, p35_C_N80k_s2, p35_C_N80k_s3, s4_Isum_N80k_s1, s4_Isum_N80k_s2, s4_Isum_N80k_s3, s4_Iatt_N80k_s1, s4_Iattmax_N80k_s1 |
| pre-check | 384 | $\mathcal{N}(0, 0.02^2)$ | 1e-2, constant | Adam, device | p4_step0b_M0 |
| pre-check | 64 | $\mathcal{N}(0, 0.02^2)$ | 1e-2, constant | Adam, device | p4_step0b_M0_d64 |
| pre-check | 384 | $\mathcal{N}(0, 1)$ | 5$\times$ backbone lr | Adam, device | p4_step0b_M0_rB |
| pre-check | 64 | $\mathcal{N}(0, 1)$ | 5$\times$ backbone lr | Adam, device | p4_step0b_M0_rB_d64 |
| pre-check, low $E$ | 384 | $\mathcal{N}(0, 0.02^2)$ | 1e-2, constant | Adam, device | p4_step0c_M0_lowE |
| pre-check, low $E$ | 384 | $\mathcal{N}(0, 0.02^2)$; full names: dense dump | 1e-2, constant | Adam, device | p4_5b_M0_dump_lowE |
| pre-check, low $E$ | 384 | $\mathcal{N}(0, 0.02^2)$ | max(1e-2, 0.03/$\sqrt{t}$) | Adam, device | p4_5b_M0_sqrt_a003 |
| pre-check, low $E$ | 384 | $\mathcal{N}(0, 0.02^2)$ | max(1e-2, 0.05/$\sqrt{t}$) | Adam, device | p4_5b_M0_sqrt_a005 |
| pre-check, low $E$ | 384 | $\mathcal{N}(0, 0.02^2)$ | max(1e-2, 0.08/$\sqrt{t}$) | Adam, device | p4_5b_M0_sqrt_a008 |
| pre-check, low $E$ | 384 | $\mathcal{N}(0, 0.02^2)$ | max(1e-2, 0.12/$\sqrt{t}$) | Adam, device | p4_5b_M0_sqrt_a012 |
| pre-check, low $E$ | 384 | $\mathcal{N}(0, 0.02^2)$ | max(1e-2, 0.2/$\sqrt{t}$) | Adam, device | p4_5b_M0_sqrt_a020 |
| pre-check, low $E$ | 384 | $\mathcal{N}(0, 0.02^2)$ | $\eta$ = 0.08 | AdaGrad, device | p4_5b_M0_adagrad_008 |
| text 38M | 512 | $\mathcal{N}(0, 0.02^2)$ | 1e-2, constant | 8-bit Adam, host | p4_4c_M_512, p4_4c_M_512_s2, p4_4c_M_512_s3, p4_4c_M_512_rerun, p4_4c_M_512_W1, p4_4c_M_512_W4, p4_4c_M_512_W16, p4_4c_M_512_W64 |
| text 38M | 512 | $\mathcal{N}(0, 0.02^2)$ | max(1e-2, 0.08/$\sqrt{t}$) | 8-bit Adam, host | p4_5b_M_lr_sqrt_512, p4_5b_M_lr_sqrt_512_s2, p4_5b_M_lr_sqrt_512_s3 |
| text 133M | 960 | $\mathcal{N}(0, 0.02^2)$ | 1e-2, constant | 8-bit Adam, host | p4_M_std, p4_M_std_s2, p4_M_std_s3, p4_G_std, p4_MG, p4_5b_M_mask_oracle |
| text 133M | 960 | $\mathcal{N}(0, 0.02^2)$ | max(1e-2, 0.08/$\sqrt{t}$) | 8-bit Adam, host | p4_5b_M_lr_sqrt_a008, p4_5b_M_lr_sqrt_a008_s2, p4_5b_M_lr_sqrt_a008_s3 |
| text 133M | 960 | $\mathcal{N}(0, 0.02^2)$ | 3e-2 at df $\le$ 30, else 1e-2 | 8-bit Adam, host | p4_5b_M_lr_df |
| text 133M | 960 | $\mathcal{N}(0, 0.02^2)$ | 3e-2 at df $\le$ 30 (entities), else 1e-2 | 8-bit Adam, host | p4_5b_M_lr_bio |
| text 133M | 960 | $\mathcal{N}(0, 0.02^2)$ | $\eta$ = 0.08, fp16 accumulator | AdaGrad, host | p4_5b_M_adagrad_960_f16 |
| text 340M | 1536 | $\mathcal{N}(0, 0.02^2)$ | 1e-2, constant | 8-bit Adam, host | p4_4c_M_1536, p4_4c_M_1536_s2, p4_4c_M_1536_s3 |
| text 340M | 1536 | $\mathcal{N}(0, 0.02^2)$ | max(1e-2, 0.08/$\sqrt{t}$) | 8-bit Adam, host | p4_5b_M_lr_sqrt_1536, p4_5b_M_lr_sqrt_1536_s2, p4_5b_M_lr_sqrt_1536_s3 |
| text 760M | 2304 | $\mathcal{N}(0, 0.02^2)$ | 1e-2, constant | 8-bit Adam, host, int8 rows | p4_5a_M_2304_int8 |
| text 760M | 2304 | $\mathcal{N}(0, 0.02^2)$ | max(1e-2, 0.08/$\sqrt{t}$) | 8-bit Adam, host, int8 rows | p4_5b_M_lr_sqrt_2304_int8, p4_5b_M_lr_sqrt_2304_int8_s2, p4_5b_M_lr_sqrt_2304_int8_s3 |
| text looped | 1856 | $\mathcal{N}(0, 0.02^2)$ | 1e-2, constant | 8-bit Adam, host | p4_G, p4_M |
| text MoE | 512 | $\mathcal{N}(0, 0.02^2)$ | 1e-2, constant | 8-bit Adam, host | p4_4c_MoE_M_512 |
| text MoE + shared | 512 | $\mathcal{N}(0, 0.02^2)$ | 1e-2, constant | 8-bit Adam, host | p4_4c_MoE_M_shared_512, p4_4c_MoE_M_shared_512_s2, p4_4c_MoE_M_shared_512_s3 |
| Wikipedia 133M | 960 | $\mathcal{N}(0, 0.02^2)$ | 1e-2, constant | 8-bit Adam, host | p4b_M_std_al, p4b_M_std_al_s2, p4b_M_std_al_s3, p4b_M_std_al_wm |
| Wikipedia 133M | 960 | $\mathcal{N}(0, 0.02^2)$ | max(1e-2, 0.08/$\sqrt{t}$) | 8-bit Adam, host | p4b_M_rec_wiki_oracle_sqrt, p4b_M_rec_wiki_oracle_sqrt_s2, p4b_M_rec_wiki_oracle_sqrt_s3 |

**Трассировка:**

| строка | прогоны | файл | записи |
|---|---|---|---|
| bioS 40K | p35_cal36_N40k_s1 | `results/<run>/config.json`, `result.json` | bioS |
| bioS 80K | p35_cal36_N80k_s1, p35_A_N80k_s2, p35_A_N80k_s3, p35_C_N80k_s1, p35_C_N80k_s2, p35_C_N80k_s3, s4_Isum_N80k_s1, s4_Isum_N80k_s2, s4_Isum_N80k_s3, s4_Iatt_N80k_s1, s4_Iattmax_N80k_s1 | `results/<run>/config.json`, `result.json` | bioS |
| bioS 80K wide | p35_B_N80k_s1 | `results/<run>/config.json`, `result.json` | bioS |
| bioS 20K, App.~\ref{app:loop} | p3c_A_s1, p3c_A_s2, p3c_A_s3, rv_R1_s4 | `results/<run>/config.json`, `result.json` | bioS |
| bioS 20K, App.~\ref{app:loop} | rv_R2p_s1, rv_R2p_s2, rv_R2p_s3 | `results/<run>/config.json`, `result.json` | bioS |
| bioS 20K, App.~\ref{app:loop} | rv_R3p_s1_lr1.5e-3, rv_R3p_s2_lr1.5e-3, rv_R3p_s3_lr1.5e-3 | `results/<run>/config.json`, `result.json` | bioS |
| pre-check | p4_step0b_M0, p4_step0b_M0_d64, p4_step0b_M0_rB, p4_step0b_M0_rB_d64 | `results/<run>/config.json`, `result.json` | текст |
| pre-check, low $E$ | p4_step0c_A0_lowE, p4_step0c_M0_lowE, p4_5b_M0_dump_lowE, p4_5b_M0_sqrt_a003, p4_5b_M0_sqrt_a005, p4_5b_M0_sqrt_a008, p4_5b_M0_sqrt_a012, p4_5b_M0_sqrt_a020, p4_5b_M0_adagrad_008 | `results/<run>/config.json`, `result.json` | текст |
| text 38M | p4_4c_A_512, p4_4c_A_512_s2, p4_4c_A_512_s3, p4_4c_M_512, p4_4c_M_512_s2, p4_4c_M_512_s3, p4_4c_M_512_rerun, p4_4c_M_512_W1, p4_4c_M_512_W4, p4_4c_M_512_W16, p4_4c_M_512_W64, p4_5b_M_lr_sqrt_512, p4_5b_M_lr_sqrt_512_s2, p4_5b_M_lr_sqrt_512_s3 | `results/<run>/config.json`, `result.json` | текст |
| text 133M | p4_A_std, p4_A_std_s2, p4_A_std_s3, p4_M_std, p4_M_std_s2, p4_M_std_s3, p4_G_std, p4_MG, p4_A_std_text, p4_A_std_text750, p4_5b_M_lr_sqrt_a008, p4_5b_M_lr_sqrt_a008_s2, p4_5b_M_lr_sqrt_a008_s3, p4_5b_M_lr_df, p4_5b_M_lr_bio, p4_5b_M_mask_oracle, p4_5b_M_adagrad_960_f16 | `results/<run>/config.json`, `result.json` | текст |
| text 340M | p4_4c_A_1536, p4_4c_A_1536_s2, p4_4c_A_1536_s3, p4_4c_M_1536, p4_4c_M_1536_s2, p4_4c_M_1536_s3, p4_5b_M_lr_sqrt_1536, p4_5b_M_lr_sqrt_1536_s2, p4_5b_M_lr_sqrt_1536_s3 | `results/<run>/config.json`, `result.json` | текст |
| text 760M | p4_5a_A_2304, p4_5a_A_2304_s2, p4_5a_A_2304_s3, p4_5a_M_2304_int8, p4_5b_M_lr_sqrt_2304_int8, p4_5b_M_lr_sqrt_2304_int8_s2, p4_5b_M_lr_sqrt_2304_int8_s3 | `results/<run>/config.json`, `result.json` | текст |
| text looped | p4_A, p4_G, p4_M | `results/<run>/config.json`, `result.json` | текст |
| text MoE | p4_4c_MoE_512, p4_4c_MoE_512_s2, p4_4c_MoE_512_s3, p4_4c_MoE_M_512 | `results/<run>/config.json`, `result.json` | текст |
| text MoE + shared | p4_4c_MoE_shared_512, p4_4c_MoE_M_shared_512, p4_4c_MoE_M_shared_512_s2, p4_4c_MoE_M_shared_512_s3 | `results/<run>/config.json`, `result.json` | текст |
| Wikipedia 133M | p4b_A_std, p4b_A_std_s2, p4b_A_std_s3, p4b_M_std_al, p4b_M_std_al_s2, p4b_M_std_al_s3, p4b_M_std_al_wm, p4b_M_rec_wiki_oracle_sqrt, p4b_M_rec_wiki_oracle_sqrt_s2, p4b_M_rec_wiki_oracle_sqrt_s3 | `results/<run>/config.json`, `result.json` | текст |

Ключи — bioS: `config.{n_layer, loop_iters, n_embd, n_head, block_size, learning_rate, warmup_frac, warmup_iters, min_lr, weight_decay, beta1, beta2, grad_clip, dtype, memory, mem_dim, mem_lr_mult}`, `bios.vocab_size`, `tokens_per_iter`, `max_iters`, result `params.backbone`; текст: `n_layer, loop_iters, n_embd, n_head, block_size, vocab_size, batch_tokens, n_steps, learning_rate, warmup, min_lr_frac, weight_decay, beta1, beta2, grad_clip, params, mem_mode, mem_dim, mem_init_std, mem_row_lr, mem_row_lr_mult, mem_row_lr_sqrt_a, mem_row_lr_df(_max, _bio), mem_init_rows, mem_row_opt, mem_row_adagrad_lr, mem_row_adagrad_acc, mem_rows_int8`, result `moe.params_active_per_token`.

**Не из записей (код прогонов):**

- bf16 — train_p4.py: torch.autocast(dtype=torch.bfloat16)
- bf16 — train.py: dtype = bfloat16 (config.json) under torch.autocast
- AdamW — model.configure_optimizers: torch.optim.AdamW
- cosine — train.py get_lr: lr_schedule = cosine
- cosine — train_p4.py lr_at: cosine to learning_rate · min_lr_frac
- 8-bit Adam, host — memory_bus.Adam8bit (betas of the backbone, no weight decay)
- Adam, device — train_p4.py: the table -- a group of the AdamW, weight decay 0
- Adam, device — model.configure_optimizers: the memory group, weight decay 0
- warm-up steps — train.py: warmup_iters = max(1, int(warmup_frac · max_iters)) when warmup_iters = 0 (config.json keeps warmup_frac)
- 1 — memory.py: PersonMemory randn; IndexMemory randn · mem_init_std, default 1.0 (model.GPTConfig)
