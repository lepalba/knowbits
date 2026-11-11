# Таб. R7 — шаг строки в её собственном времени: lr(t) = max(1e-2, a/√t), a = 0.08, t — счётчик обновлений строки; стенд текста d = 960, n = 3 (среднее ± sd)

| рука | κ, E = 10 | 30 | 100 | 300 | recall, E = 10 | подмена k = 0, E = 10 | val | ток/с |
|---|---|---|---|---|---|---|---|---|
| M-lr-sqrt-960 | 94.25 ± 0.36 | 97.83 ± 0.57 | 98.63 ± 0.34 | 98.91 ± 0.10 | 94.1 ± 0.6 | 96.8 ± 0.7 | 3.1375 ± 0.0025 | 62062 ± 343 |
| M-std-960 | 77.04 ± 1.73 | 97.00 ± 0.42 | 98.87 ± 0.27 | 99.28 ± 0.21 | 62.7 ± 0.7 | 80.0 (сид 1) | 3.1368 ± 0.0054 | 65639 ± 3777 |
| A-std-960 | 30.68 ± 0.46 | 80.04 ± 1.79 | 95.51 ± 0.38 | 98.37 ± 0.14 | 33.7 ± 2.7 | — | 3.1880 ± 0.0037 | 102169 ± 5296 |

**Стенд пола (bioS, ствол 5M), один сид:**

| рука | κ, E = 1 | 2 | 3 | 5 | 10 | 30 | 100 | 300 |
|---|---|---|---|---|---|---|---|---|
| M₀ lowE | 10.60 | 28.08 | 50.76 | 71.28 | 84.52 | 96.60 | 97.80 | 98.04 |
| √t, a = 0.08 | 34.72 | 64.00 | 78.24 | 87.76 | 95.48 | 97.96 | 98.20 | 98.56 |

Подмена — строка, k = 0, 500 человек на сид (`swap_by_k.json`); у M-std-960 — только сид 1. Ток/с — медиана по логу.

**Трассировка:**

| рука | метрика | файл | ключ |
|---|---|---|---|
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
| p4_step0c_M0_lowE | κ(E) | `results/p4_step0c_M0_lowE/result.json` | `by_class[E].kappa` |
| p4_5b_M0_sqrt_a008 | κ(E) | `results/p4_5b_M0_sqrt_a008/result.json` | `by_class[E].kappa` |
