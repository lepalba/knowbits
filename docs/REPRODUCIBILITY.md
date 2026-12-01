# Reproducibility

Release reproduces the original run within GPU kernel non-determinism: release vs. original run — max relative divergence 4.36e-3 on steps 200–300; two identical copies of the original commit (086d94b, seed 1) — 7.04e-3. Divergence is ~1e-6 through step ~30–50 and saturates afterwards. (`results/repro_check/p4_4c_A_512.json`; the copies — `results/repro_check/noise_control/`, with `source.json`.)

**Reproducibility check.** `scripts/repro_check.sh <run-logs dir>` (one GPU) clones this repository clean, runs the first 300 steps of
A-std-512 and M-std-512 (phase 4c) — `train_p4 --stop_after=301`: the same runs, schedule, data, seeds and memory as the full budget — and
compares the train loss step by step with the saved `log.csv` of the original runs (`analysis/repro_compare.py`; the logs checked against
`manifests/run_logs.json`). Criterion: agreement within bf16 noise — relative divergence ≤ 1e-3 at step 300 and at every logged step of
200–300. Result (`results/repro_check/*.json`): Reproducibility 2026-10-21, commit 2d7efa0 (release item 7), clean clone, 300 steps of the same runs: p4_4c_A_512_repro: rel at step 300 2.05e-03, max rel over 200..300 4.36e-03, step 0 0.00e+00 -> NOT OK (tol 0.001); p4_4c_M_512_repro: rel at step 300 3.85e-04, max rel over 200..300 4.29e-03, step 0 0.00e+00 -> NOT OK (tol 0.001) -> NOT OK.
