# Таб. R7 — шаг строки в её собственном времени: lr(t) = max(1e-2, a/√t), a = 0.08, t — счётчик обновлений строки; стенд текста d = 512, 960, 1536 и 2304 (n = 3, среднее ± sd; M-std-512 — четыре прогона; M-std-2304 — один сид; при d = 2304 строки int8)

| рука | κ, E = 10 | 30 | 100 | 300 | recall, E = 10 | подмена k = 0, E = 10 | val | ток/с |
|---|---|---|---|---|---|---|---|---|
| M-lr-sqrt-512 | 86.41 ± 2.22 | 95.59 ± 0.13 | 97.37 ± 0.54 | 98.35 ± 0.65 | 78.2 ± 6.2 | 87.7 ± 3.5 | 3.4035 ± 0.0099 | 158515 ± 3808 |
| M-std-512 | 66.47 ± 6.57 | 95.41 ± 0.68 | 97.94 ± 0.42 | 98.39 ± 0.27 | 52.4 ± 2.0 | 74.1 ± 1.1 | 3.4015 ± 0.0041 | 159086 ± 4640 |
| A-std-512 | 4.07 ± 1.84 | 10.75 ± 3.19 | 49.71 ± 7.37 | 78.19 ± 6.71 | 1.5 ± 0.2 | — | 3.4358 ± 0.0056 | 267626 ± 1084 |
| M-lr-sqrt-960 | 94.25 ± 0.36 | 97.83 ± 0.57 | 98.63 ± 0.34 | 98.91 ± 0.10 | 94.1 ± 0.6 | 96.8 ± 0.7 | 3.1375 ± 0.0025 | 62062 ± 343 |
| M-std-960 | 77.04 ± 1.73 | 97.00 ± 0.42 | 98.87 ± 0.27 | 99.28 ± 0.21 | 62.7 ± 0.7 | 80.0 (сид 1) | 3.1368 ± 0.0054 | 65639 ± 3777 |
| A-std-960 | 30.68 ± 0.46 | 80.04 ± 1.79 | 95.51 ± 0.38 | 98.37 ± 0.14 | 33.7 ± 2.7 | — | 3.1880 ± 0.0037 | 102169 ± 5296 |
| M-lr-sqrt-1536 | 95.37 ± 0.06 | 98.60 ± 0.08 | 99.13 ± 0.20 | 99.20 ± 0.07 | 97.3 ± 0.2 | 98.4 ± 0.2 | 3.0239 ± 0.0034 | 35032 ± 2179 |
| M-std-1536 | 80.53 ± 1.84 | 97.16 ± 0.42 | 99.21 ± 0.08 | 99.39 ± 0.02 | 69.2 ± 1.1 | 84.0 (сид 1) | 3.0242 ± 0.0027 | 36497 ± 90 |
| A-std-1536 | 62.51 ± 3.83 | 91.05 ± 2.34 | 97.45 ± 0.63 | 98.89 ± 0.40 | 71.1 ± 3.6 | — | 3.0439 ± 0.0014 | 46417 ± 2084 |
| M-lr-sqrt-2304, строки int8 | 91.47 ± 1.80 | 97.04 ± 0.94 | 98.19 ± 0.46 | 98.97 ± 0.22 | 95.7 ± 0.6 | 97.3 ± 0.4 | 2.9820 ± 0.0142 | 15993 ± 58 |
| M-std-2304, строки int8 | 76.88 | 94.92 | 98.08 | 98.92 | 67.3 | 75.8 (сид 1) | 3.0078 | 15266 |
| A-std-2304 | 77.12 ± 3.00 | 94.57 ± 1.13 | 98.36 ± 0.11 | 99.28 ± 0.21 | 82.9 ± 0.7 | — | 2.9777 ± 0.0056 | 19453 ± 587 |

**Стенд пола (bioS, ствол 5M), один сид:**

| рука | κ, E = 1 | 2 | 3 | 5 | 10 | 30 | 100 | 300 |
|---|---|---|---|---|---|---|---|---|
| M₀ lowE | 10.60 | 28.08 | 50.76 | 71.28 | 84.52 | 96.60 | 97.80 | 98.04 |
| √t, a = 0.08 | 34.72 | 64.00 | 78.24 | 87.76 | 95.48 | 97.96 | 98.20 | 98.56 |

Подмена — строка, k = 0, 500 человек на сид (`swap_by_k.json`); у M-std-960 — только сид 1. Ток/с — медиана по логу; у M-lr-sqrt-1536, M-lr-sqrt-2304 и A-std-2304 (сиды 2–3) — под сторонней нагрузкой на CPU (в сравнения скорости не идут). M-std-512 — сиды 1–3 и повтор сида 1 на коде 07.11 (`p4_4c_M_512_rerun`).

**Трассировка:**

| рука | метрика | файл | ключ |
|---|---|---|---|
| p4_5b_M_lr_sqrt_512 | κ(E), recall, val | `results/p4_5b_M_lr_sqrt_512/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_5b_M_lr_sqrt_512 | подмена | `results/p4_5b_M_lr_sqrt_512/swap_by_k.json` | `by_class[10].by_k[0].row` |
| p4_5b_M_lr_sqrt_512 | ток/с | `results/p4_5b_M_lr_sqrt_512/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_5b_M_lr_sqrt_512_s2 | κ(E), recall, val | `results/p4_5b_M_lr_sqrt_512_s2/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_5b_M_lr_sqrt_512_s2 | подмена | `results/p4_5b_M_lr_sqrt_512_s2/swap_by_k.json` | `by_class[10].by_k[0].row` |
| p4_5b_M_lr_sqrt_512_s2 | ток/с | `results/p4_5b_M_lr_sqrt_512_s2/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_5b_M_lr_sqrt_512_s3 | κ(E), recall, val | `results/p4_5b_M_lr_sqrt_512_s3/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_5b_M_lr_sqrt_512_s3 | подмена | `results/p4_5b_M_lr_sqrt_512_s3/swap_by_k.json` | `by_class[10].by_k[0].row` |
| p4_5b_M_lr_sqrt_512_s3 | ток/с | `results/p4_5b_M_lr_sqrt_512_s3/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_4c_M_512 | κ(E), recall, val | `results/p4_4c_M_512/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_4c_M_512 | подмена | `results/p4_4c_M_512/swap_by_k.json` | `by_class[10].by_k[0].row` |
| p4_4c_M_512 | ток/с | `results/p4_4c_M_512/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_4c_M_512_rerun | κ(E), recall, val | `results/p4_4c_M_512_rerun/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_4c_M_512_rerun | подмена | `results/p4_4c_M_512_rerun/swap_by_k.json` | `by_class[10].by_k[0].row` |
| p4_4c_M_512_rerun | ток/с | `results/p4_4c_M_512_rerun/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_4c_M_512_s2 | κ(E), recall, val | `results/p4_4c_M_512_s2/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_4c_M_512_s2 | подмена | `results/p4_4c_M_512_s2/swap_by_k.json` | `by_class[10].by_k[0].row` |
| p4_4c_M_512_s2 | ток/с | `results/p4_4c_M_512_s2/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_4c_M_512_s3 | κ(E), recall, val | `results/p4_4c_M_512_s3/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_4c_M_512_s3 | подмена | `results/p4_4c_M_512_s3/swap_by_k.json` | `by_class[10].by_k[0].row` |
| p4_4c_M_512_s3 | ток/с | `results/p4_4c_M_512_s3/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_4c_A_512 | κ(E), recall, val | `results/p4_4c_A_512/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_4c_A_512 | ток/с | `results/p4_4c_A_512/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_4c_A_512_s2 | κ(E), recall, val | `results/p4_4c_A_512_s2/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_4c_A_512_s2 | ток/с | `results/p4_4c_A_512_s2/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_4c_A_512_s3 | κ(E), recall, val | `results/p4_4c_A_512_s3/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_4c_A_512_s3 | ток/с | `results/p4_4c_A_512_s3/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_5b_M_lr_sqrt_a008 | κ(E), recall, val | `results/p4_5b_M_lr_sqrt_a008/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_5b_M_lr_sqrt_a008 | подмена | `results/p4_5b_M_lr_sqrt_a008/swap_by_k.json` | `by_class[10].by_k[0].row` |
| p4_5b_M_lr_sqrt_a008 | ток/с | `results/p4_5b_M_lr_sqrt_a008/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_5b_M_lr_sqrt_a008_s2 | κ(E), recall, val | `results/p4_5b_M_lr_sqrt_a008_s2/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_5b_M_lr_sqrt_a008_s2 | подмена | `results/p4_5b_M_lr_sqrt_a008_s2/swap_by_k.json` | `by_class[10].by_k[0].row` |
| p4_5b_M_lr_sqrt_a008_s2 | ток/с | `results/p4_5b_M_lr_sqrt_a008_s2/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_5b_M_lr_sqrt_a008_s3 | κ(E), recall, val | `results/p4_5b_M_lr_sqrt_a008_s3/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_5b_M_lr_sqrt_a008_s3 | подмена | `results/p4_5b_M_lr_sqrt_a008_s3/swap_by_k.json` | `by_class[10].by_k[0].row` |
| p4_5b_M_lr_sqrt_a008_s3 | ток/с | `results/p4_5b_M_lr_sqrt_a008_s3/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_M_std | κ(E), recall, val | `results/p4_M_std/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_M_std | подмена | `results/p4_M_std/swap_by_k.json` | `by_class[10].by_k[0].row` |
| p4_M_std | ток/с | `results/p4_M_std/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_M_std_s2 | κ(E), recall, val | `results/p4_M_std_s2/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_M_std_s2 | ток/с | `results/p4_M_std_s2/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_M_std_s3 | κ(E), recall, val | `results/p4_M_std_s3/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_M_std_s3 | ток/с | `results/p4_M_std_s3/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_A_std | κ(E), recall, val | `results/p4_A_std/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_A_std | ток/с | `results/p4_A_std/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_A_std_s2 | κ(E), recall, val | `results/p4_A_std_s2/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_A_std_s2 | ток/с | `results/p4_A_std_s2/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_A_std_s3 | κ(E), recall, val | `results/p4_A_std_s3/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_A_std_s3 | ток/с | `results/p4_A_std_s3/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_5b_M_lr_sqrt_1536 | κ(E), recall, val | `results/p4_5b_M_lr_sqrt_1536/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_5b_M_lr_sqrt_1536 | подмена | `results/p4_5b_M_lr_sqrt_1536/swap_by_k.json` | `by_class[10].by_k[0].row` |
| p4_5b_M_lr_sqrt_1536 | ток/с | `results/p4_5b_M_lr_sqrt_1536/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_5b_M_lr_sqrt_1536_s2 | κ(E), recall, val | `results/p4_5b_M_lr_sqrt_1536_s2/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_5b_M_lr_sqrt_1536_s2 | подмена | `results/p4_5b_M_lr_sqrt_1536_s2/swap_by_k.json` | `by_class[10].by_k[0].row` |
| p4_5b_M_lr_sqrt_1536_s2 | ток/с | `results/p4_5b_M_lr_sqrt_1536_s2/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_5b_M_lr_sqrt_1536_s3 | κ(E), recall, val | `results/p4_5b_M_lr_sqrt_1536_s3/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_5b_M_lr_sqrt_1536_s3 | подмена | `results/p4_5b_M_lr_sqrt_1536_s3/swap_by_k.json` | `by_class[10].by_k[0].row` |
| p4_5b_M_lr_sqrt_1536_s3 | ток/с | `results/p4_5b_M_lr_sqrt_1536_s3/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_4c_M_1536 | κ(E), recall, val | `results/p4_4c_M_1536/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_4c_M_1536 | подмена | `results/p4_4c_M_1536/swap_by_k.json` | `by_class[10].by_k[0].row` |
| p4_4c_M_1536 | ток/с | `results/p4_4c_M_1536/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_4c_M_1536_s2 | κ(E), recall, val | `results/p4_4c_M_1536_s2/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_4c_M_1536_s2 | ток/с | `results/p4_4c_M_1536_s2/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_4c_M_1536_s3 | κ(E), recall, val | `results/p4_4c_M_1536_s3/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_4c_M_1536_s3 | ток/с | `results/p4_4c_M_1536_s3/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_4c_A_1536 | κ(E), recall, val | `results/p4_4c_A_1536/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_4c_A_1536 | ток/с | `results/p4_4c_A_1536/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_4c_A_1536_s2 | κ(E), recall, val | `results/p4_4c_A_1536_s2/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_4c_A_1536_s2 | ток/с | `results/p4_4c_A_1536_s2/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_4c_A_1536_s3 | κ(E), recall, val | `results/p4_4c_A_1536_s3/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_4c_A_1536_s3 | ток/с | `results/p4_4c_A_1536_s3/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_5b_M_lr_sqrt_2304_int8 | κ(E), recall, val | `results/p4_5b_M_lr_sqrt_2304_int8/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_5b_M_lr_sqrt_2304_int8 | подмена | `results/p4_5b_M_lr_sqrt_2304_int8/swap_by_k.json` | `by_class[10].by_k[0].row` |
| p4_5b_M_lr_sqrt_2304_int8 | ток/с | `results/p4_5b_M_lr_sqrt_2304_int8/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_5b_M_lr_sqrt_2304_int8_s2 | κ(E), recall, val | `results/p4_5b_M_lr_sqrt_2304_int8_s2/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_5b_M_lr_sqrt_2304_int8_s2 | подмена | `results/p4_5b_M_lr_sqrt_2304_int8_s2/swap_by_k.json` | `by_class[10].by_k[0].row` |
| p4_5b_M_lr_sqrt_2304_int8_s2 | ток/с | `results/p4_5b_M_lr_sqrt_2304_int8_s2/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_5b_M_lr_sqrt_2304_int8_s3 | κ(E), recall, val | `results/p4_5b_M_lr_sqrt_2304_int8_s3/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_5b_M_lr_sqrt_2304_int8_s3 | подмена | `results/p4_5b_M_lr_sqrt_2304_int8_s3/swap_by_k.json` | `by_class[10].by_k[0].row` |
| p4_5b_M_lr_sqrt_2304_int8_s3 | ток/с | `results/p4_5b_M_lr_sqrt_2304_int8_s3/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_5a_M_2304_int8 | κ(E), recall, val | `results/p4_5a_M_2304_int8/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_5a_M_2304_int8 | подмена | `results/p4_5a_M_2304_int8/swap_by_k.json` | `by_class[10].by_k[0].row` |
| p4_5a_M_2304_int8 | ток/с | `results/p4_5a_M_2304_int8/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_5a_A_2304 | κ(E), recall, val | `results/p4_5a_A_2304/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_5a_A_2304 | ток/с | `results/p4_5a_A_2304/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_5a_A_2304_s2 | κ(E), recall, val | `results/p4_5a_A_2304_s2/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_5a_A_2304_s2 | ток/с | `results/p4_5a_A_2304_s2/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_5a_A_2304_s3 | κ(E), recall, val | `results/p4_5a_A_2304_s3/result.json` | `by_class[E].kappa`, `by_class[10].recall.mean`, `val_loss` |
| p4_5a_A_2304_s3 | ток/с | `results/p4_5a_A_2304_s3/log_summary.json` | `tokens_per_s_median` (медиана `tokens_per_s` в log.csv архива) |
| p4_step0c_M0_lowE | κ(E) | `results/p4_step0c_M0_lowE/result.json` | `by_class[E].kappa` |
| p4_5b_M0_sqrt_a008 | κ(E) | `results/p4_5b_M0_sqrt_a008/result.json` | `by_class[E].kappa` |
