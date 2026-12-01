## 1. FineWeb-Edu + bioS: A-std / M-std at d = 512 / 960 / 1536 (tables R3, R6)

### Data

    FW=$KNOWBITS_DATA_ROOT/fineweb_edu/sample/10BT
    D=$KNOWBITS_DATA_ROOT/phase4
    huggingface-cli download HuggingFaceFW/fineweb-edu sample/10BT/000_00000.parquet sample/10BT/001_00000.parquet \
        --repo-type dataset --local-dir $KNOWBITS_DATA_ROOT/fineweb_edu
    sha256sum $FW/*.parquet          # must match manifests/fineweb_edu.json -> parquet

    python data/phase4/stand.py people $D/stand_4a --classes 4a                     # bioS people by exposure class (generator as is)
    python data/phase4/tokenizer.py train --out $D/tokenizer_16k.json --text $FW/000_00000.parquet $FW/001_00000.parquet --stand $D/stand_4a
    python data/phase4/mix.py --stand $D/stand_4a --tokenizer $D/tokenizer_16k.json \
        --text $FW/000_00000.parquet $FW/001_00000.parquet --out $D/mix_4a           # 750M text + val 10M + bioS; one epoch = 4 096 steps
    python data/phase4/index.py $D/mix_4a --stand $D/stand_4a --tokenizer $D/tokenizer_16k.json --workers 12   # R1 index + admission table
    # text-only controls (the "unloading" block of R3): the same documents, no bioS
    python data/phase4/mix.py --tokenizer $D/tokenizer_16k.json --text $FW/000_00000.parquet $FW/001_00000.parquet \
        --text-tokens 750000000 --val-tokens 10000000 --out $D/mix_text750
    python data/phase4/mix.py --tokenizer $D/tokenizer_16k.json --text $FW/000_00000.parquet $FW/001_00000.parquet \
        --text-tokens 750000000 --val-tokens 10000000 --extra-text-tokens 330000000 --out $D/mix_text

`manifests/fineweb_edu.json` names the documents of every mix — row ranges in file / row order, the first and last id, the sha256 of the
id list — and the sha256 of `train.bin`, `val.bin`, `docs.npz` of each mix; the id lists themselves: `manifests/mix_4a_{train,val}_ids.txt.gz`
(also the first part of `mix_text` and `mix_text750`) and `manifests/mix_text_extra_ids.txt.gz` (the extra documents of `mix_text`, read
after the val slice). Regenerate with `python data/phase4/fineweb_manifest.py --parquet ... --mix ... --out ... --ids`.

### Runs (one command each; the run key is the directory in `results/`)

| table cell | command | run key |
|---|---|---|
| R3 / R6 d = 960, A-std, seed 1 / 2 / 3 | `python executables/python/train_p4.py config/p4_A_std.py` (`_s2.py`, `_s3.py`) | `p4_A_std`, `p4_A_std_s2`, `p4_A_std_s3` |
| R3 / R6 d = 960, M-std, seed 1 / 2 / 3 | `python executables/python/train_p4.py config/p4_M_std.py` (`_s2.py`, `_s3.py`) | `p4_M_std`, `p4_M_std_s2`, `p4_M_std_s3` |
| R6 d = 512, A-std / M-std | `python executables/python/train_p4.py config/p4_4c_A_512.py` / `config/p4_4c_M_512.py` | `p4_4c_A_512`, `p4_4c_M_512` |
| R6 d = 1536, A-std / M-std | `python executables/python/train_p4.py config/p4_4c_A_1536.py` / `config/p4_4c_M_1536.py` | `p4_4c_A_1536`, `p4_4c_M_1536` |
| R6 d = 512, MoE (E = 13) / MoE + M-std | `python executables/python/train_p4.py config/p4_4c_MoE_512.py` / `config/p4_4c_MoE_M_512.py` | `p4_4c_MoE_512`, `p4_4c_MoE_M_512` |
| R6 d = 512, MoE + shared expert / MoE + shared expert + M-std | `python executables/python/train_p4.py config/p4_4c_MoE_shared_512.py` / `config/p4_4c_MoE_M_shared_512.py` | `p4_4c_MoE_shared_512`, `p4_4c_MoE_M_shared_512` |
| B3 window sweep, M-std-512 with W = 1 / 4 / 16 / 64 (seed 1) | `python executables/python/train_p4.py config/p4_4c_M_512_W1.py` (`_W4.py`, `_W16.py`, `_W64.py`) | `p4_4c_M_512_W1`, `p4_4c_M_512_W4`, `p4_4c_M_512_W16`, `p4_4c_M_512_W64` |
| E1 / R7 / Fig. R7, runs at 760M: A-std-2304, seed 1 / 2 / 3; M-std-2304 with int8 rows (seed 1) | `python executables/python/train_p4.py config/p4_5a_A_2304.py` (`_s2.py`, `_s3.py`) / `config/p4_5a_M_2304_int8.py` | `p4_5a_A_2304`, `p4_5a_A_2304_s2`, `p4_5a_A_2304_s3`, `p4_5a_M_2304_int8` |
| Appendix D, a same-seed rerun of M-std-512 | `python executables/python/train_p4.py config/p4_4c_M_512_rerun.py` | `p4_4c_M_512_rerun` |
| R3 unloading, text only 1.07B | `python executables/python/train_p4.py config/p4_A_std_text.py` | `p4_A_std_text` |
| R3 unloading, text only 750M ×1.43 | `python executables/python/train_p4.py config/p4_A_std_text750.py` | `p4_A_std_text750` |
| R3 / Fig. R2 / Tab. B1, G-std — the hashed key without admission (seed 1) | `python executables/python/train_p4.py config/p4_G_std.py` | `p4_G_std` |
| R3 / Fig. R2, M+G-std — both keys in one sum (seed 1) | `python executables/python/train_p4.py config/p4_MG.py` | `p4_MG` |

Seeds are fixed in the configs (`seed`, `mem_seed`). M-std keeps its table (5.08M rows × d, bf16, 8-bit Adam) on the host: ≈ 20 GB of RAM
at d = 960, ≈ 31 GB at d = 1536. κ by exposure class E, recall, the row swap, val and PopQA are computed at the end of a run into
`result.json` (`by_class[E].kappa`, `by_class[E].recall.mean`, `by_class[E].swap`, `val_loss`, `popqa`).

### Evaluations after a run

    python analysis/p4b_kreal_precheck.py $KNOWBITS_OUT_ROOT/out/p4_A_std $KNOWBITS_OUT_ROOT/out/p4_M_std --k 64 --queries 1000 --pairs 0
        # κ-real@64 and greedy extraction on bioS (pre-check of the measure) -> out/p4_M_std/kreal_precheck_k64.json
    python analysis/p4_popqa_format.py $KNOWBITS_OUT_ROOT/out/p4_M_std $KNOWBITS_OUT_ROOT/out/p4_M_std_s2 $KNOWBITS_OUT_ROOT/out/p4_M_std_s3 --fixed
        # PopQA with the repaired decoding (the first new token never blank) -> popqa_fixed.json
    python analysis/p4_swap_by_k.py $KNOWBITS_OUT_ROOT/out/p4_4c_M_512      # row swap by the position k of the attribute -> swap_by_k.json
        # Tab. B3: also for p4_4c_M_512_s2 / _s3, _W1 / _W4 / _W16 / _W64 and _rerun (--classes 10,300)
    python analysis/s4_verdict.py ...                                          # the revision rule: max(2·sd_pooled·√(1/n₁+1/n₂), 1 pp)
    python analysis/g_load.py --g $KNOWBITS_OUT_ROOT/out/p4_G_std --m $KNOWBITS_OUT_ROOT/out/p4_M_std --classes 100,300
        # the load of the name rows (other people with the same n-gram / key, foreign n-grams in the same rows, text documents with the same
        # n-gram) and κ of the re-evaluated pairs by its bins -> g_load.json in both run directories (Tab. B1, Appendix B)

### MoE against the memory layer (Tab. R6, §7)

`results/p4_4c_MoE_512/`, `results/p4_4c_MoE_M_512/` — the MLP of every layer replaced by 13 experts of FFN(512) with a top-1 router and the Switch
balance loss 0.01, dropless (`model.MoE`, `train_p4 --moe_experts / --moe_aux`; at E = 1 the dense arm byte for byte, `tests/test_train_p4.py`):
≈ 340M parameters in all, ≈ 38M active per token; without and with the memory of M-std-512; one seed. The diagnosis of the memory arm, on
evaluation only (`analysis/p4_moe_diag.py`: κ by question type, κ on the QA people, the router by position kind, the memory gate, a linear
probe on the rows, the final labels of the answers) — `moe_diag_*.json` in both directories, with `source.json`.

Four MoE arms in Tab. R6 (the active parameters per token in their own column; MoE-512 and the shared-FFN arm with memory — seeds 1–3, the other two — one seed): MoE-512; MoE-512 + memory; MoE-512 with a
shared FFN beside the 13 routed experts in every layer (`--moe_shared`; the routed experts and the routers drawn from their own generators,
so with the routed experts off the arm is the dense model byte for byte, `tests/test_train_p4.py::test_moe_arms_3010`); the same with
memory. A further arm, not in the tables (`results/p4_4c_MoE_M_pre_512/`, Tab. A1): the routers of the two blocks after the read point take
the value of a memory-free shadow of the residual (`--moe_router_pre`; at a zero memory contribution the arm is MoE-512 byte for byte). For
every MoE arm, `moe_overlap.json` (`analysis/moe_overlap.py`) holds the Jaccard overlap of the experts that the question and the
biography positions go to, by layer.

Seeds 2 and 3 of the four d = 512 arms (A-std-512, M-std-512, MoE-512, MoE-512 with a shared FFN and memory): `results/p4_4c_*_512_s{2,3}/`,
`config/p4_4c_*_512_s{2,3}.py` — the configs of seed 1 with only the seeds changed: seed = k, mem_seed = 1234 + k (the memory arms, as the seeds
of 4a), moe_seed = 4242 + 2(k − 1) (the MoE arms; `train_p4 --moe_seed`, 4242 is seed 1 byte for byte, `tests/test_train_p4.py::test_moe_seed`).
Tab. R6 gives these arms as mean ± sd at n = 3 (tokens per second — seed 1) and, for M-std-512 against A-std-1536, the distinguishability
threshold at each E (the revision rule, max(2·sd_pooled·√(1/n₁ + 1/n₂), 1 pp)).
Seeds 2 and 3 of A-std-1536 and M-std-1536: `results/p4_4c_{A,M}_1536_s{2,3}/`, `config/p4_4c_{A,M}_1536_s{2,3}.py` (seed = k; M: mem_seed = 1234 + k); with
them Tab. R6 gives every A-std / M-std width at n = 3 and the threshold of M-std-512 against A-std-1536 at n = 3 against 3.

### Throughput behind the bus and the hot-row cache (Tab. R8)

`results/cache_check/` — M-std-960 for 2 000 steps (`train_p4 --stop_after=2000`) without and with the cache of hot rows on the GPU
(`--mem_cache_rows`, `memory_bus.CacheBus`: copies only, the host update unchanged; identity tested byte for byte, `tests/test_cache_bus.py`),
with the breakdown of the step (`bus_timing` of `result.json`) and the summary `cache_check.json` (`analysis/cache_check.py`). Result: 69 958
against 69 971 tokens/s at a hit rate of 74.8 %; the step waits for the 8-bit Adam update of the rows on the host. The two runs:

    python executables/python/train_p4.py config/p4_M_std.py --stop_after=2000 --out_dir=out/cache_check/nocache
    python executables/python/train_p4.py config/p4_M_std.py --stop_after=2000 --mem_cache_rows=2000000 --mem_cache_window=16 --out_dir=out/cache_check/cache

### Pre-registration and deviations (Appendix A of the paper)

`docs/paper/tables/A1.md` — every pre-registered expectation of the project (phases 0–3b as summary rows; from the revision of 29.09 on, row by
row): the expectation, its source, whether it was recorded before or after the numbers, the fact, the outcome, the owner's error and its
type (English; translated row by row, numbers and references as in the original; doubtful places are marked [?]); the original — `A1_ru.md`.
`A1_paper.md` — the rows of the stands reported in the paper, with both summaries (`python analysis/a1_summary.py`). `A2.md` — the agent's
deviations from the specifications recorded in the project journal, from phase 3.5 to G-std: phase, spec, what was done, the journal line
and commit, the effect on the numbers as recorded. The journal and the specs themselves are not in this repository.

### Looped backbones (Tab. C2) and the step-0 stand (Fig. R5, Tab. B2)

The looped arms of phase 4a run on the stand of section 1; the step-0 arms run on a stand of biographies only. Configurations are in
`config/`; `results/<run>/` holds each run's own json files, and `source.json` in each names the run directory, the commit of the code, the
dates of the first and last log rows and the sha256 of the run's log. One seed each. The step-0 stand (E = 10 / 30 / 100 / 300: 100K / 20K /
5K / 2K people, no text):

    python data/phase4/stand.py people $D/stand_0 --classes 0
    python data/phase4/mix.py --stand $D/stand_0 --tokenizer $D/tokenizer_16k.json --text-tokens 0 --val-tokens 0 --out $D/mix_0
    python data/phase4/index.py $D/mix_0 --stand $D/stand_0 --tokenizer $D/tokenizer_16k.json

| table / figure | arm | command | run key |
|---|---|---|---|
| C2 | **A** — loop 3⊗4, no memory | `python executables/python/train_p4.py config/p4_A.py` | `p4_A` |
| C2 | **M** — loop 3⊗4 + memory layer | `… config/p4_M.py` | `p4_M` |
| C2 | **G** — loop 3⊗4 + hashed BPE n-grams without admission (the Engram form) | `… config/p4_G.py` | `p4_G` |
| R5, R7 (b), B4 | **M₀** — 3⊗4, d = 384, memory layer, lowE stand (next section) | `… config/p4_step0c_M0_lowE.py` | `p4_step0c_M0_lowE` |
| R5 | **A₀** — 3⊗4, d = 384, no memory, lowE stand | `… config/p4_step0c_A0_lowE.py` | `p4_step0c_A0_lowE` |
| — (not in a figure) | A₀ of step 0 | `… config/p4_step0b_A0.py` | `p4_step0b_A0` |
| B2 | **M₀**, the row recipe of 4a (N(0, 0.02), constant lr 1e-2), d_v = d | `… config/p4_step0b_M0.py` | `p4_step0b_M0` |
| B2 | M₀, the recipe of bioS for the rows (N(0, 1), 5 × the backbone's scheduled lr), d_v = d | `… config/p4_step0b_M0_rB.py` | `p4_step0b_M0_rB` |
| B2 | M₀, the recipe of 4a, d_v = 64 | `… config/p4_step0b_M0_d64.py` | `p4_step0b_M0_d64` |
| B2 | M₀, the recipe of bioS, d_v = 64 | `… config/p4_step0b_M0_rB_d64.py` | `p4_step0b_M0_rB_d64` |

The lowE stand and the configurations it uses are in the next section (the row step).

### The row step (Tab. R7, Appendix B Tab. B4; phase 5b)

The rows' learning rate in the row's own time and its controls. Every arm is one seed, except M-lr-sqrt-960, M-lr-sqrt-512 and M-lr-sqrt-1536
(seeds 1–3); the bases are
M-std-960 / A-std-960 (above) and M₀ on the lowE stand (`p4_step0c_M0_lowE`, Fig. R5).

**Data.** The lowE stand — step 0 of bioS (E = 10 / 30 / 100 / 300: 100K / 20K / 5K / 2K people) plus E = 1 / 2 / 3 / 5 with 10K people each,
biographies only, the index with k_bio = 1:

    python data/phase4/stand.py people $D/stand_lowE --classes lowE
    python data/phase4/mix.py --stand $D/stand_lowE --tokenizer $D/tokenizer_16k.json --out $D/mix_lowE
    python data/phase4/index.py $D/mix_lowE --stand $D/stand_lowE --tokenizer $D/tokenizer_16k.json --k-bio 1

The dump (M₀-dump-lowE) needs A₀ on the lowE stand (`config/p4_step0c_A0_lowE.py`, run key `p4_step0c_A0_lowE`, Fig. R5) and then
`python analysis/dump_rows.py $KNOWBITS_OUT_ROOT/out/p4_step0c_A0_lowE --out $D/mix_lowE/dump_rows_A0_lowE.npz`; the value mask (M-mask-oracle)
is `python analysis/value_mask.py $D/mix_4a --out $D/mix_4a/value_mask.npy --workers 8`.

| table cell | arm | command | run key |
|---|---|---|---|
| R7, M-lr-sqrt-960, seed 1 / 2 / 3 | M-std-960, the row lr max(1e-2, a/√t), a = 0.08, t — the row's own update count | `python executables/python/train_p4.py config/p4_5b_M_lr_sqrt_a008.py` (`_s2.py`, `_s3.py`) | `p4_5b_M_lr_sqrt_a008`, `_s2`, `_s3` |
| R7 / B4, the floor stand, √t a = 0.08 | M₀ lowE, the row lr max(1e-2, a/√t) | `python executables/python/train_p4.py config/p4_5b_M0_sqrt_a008.py` | `p4_5b_M0_sqrt_a008` |
| B4, the floor stand, √t a = 0.03 / 0.05 / 0.12 / 0.20 | as above | `… config/p4_5b_M0_sqrt_a003.py` (`_a005`, `_a012`, `_a020`) | `p4_5b_M0_sqrt_a003`, `_a005`, `_a012`, `_a020` |
| B4, the floor stand, AdaGrad | M₀ lowE, the row table on AdaGrad (η = 0.08) | `… config/p4_5b_M0_adagrad_008.py` | `p4_5b_M0_adagrad_008` |
| B4, the floor stand, the dump | M₀ lowE, the full-name rows initialized by the dump of A₀ | `… config/p4_5b_M0_dump_lowE.py` | `p4_5b_M0_dump_lowE` |
| B4, d = 960, M-lr-df | the row lr 3e-2 where df ≤ 30 | `… config/p4_5b_M_lr_df.py` | `p4_5b_M_lr_df` |
| B4, d = 960, M-lr-bio | the row lr 3e-2 on the entity rows (df_bio > 0, df ≤ 30) | `… config/p4_5b_M_lr_bio.py` | `p4_5b_M_lr_bio` |
| B4, d = 960, M-mask-oracle | the gradient into the row sum only at the value positions (an oracle) | `… config/p4_5b_M_mask_oracle.py` | `p4_5b_M_mask_oracle` |
| R7, M-lr-sqrt-512, seed 1 / 2 / 3 | M-std-512 (stand of section 1, d = 512), the row lr max(1e-2, a/√t), a = 0.08 | `… config/p4_5b_M_lr_sqrt_512.py` (`_s2.py`, `_s3.py`) | `p4_5b_M_lr_sqrt_512`, `_s2`, `_s3` |
| B4, d = 960, M-adagrad-960 | M-std-960, the rows behind the bus on a sparse AdaGrad (η = 0.08, ε = 1e-10, no decay, fp16 accumulator) | `… config/p4_5b_M_adagrad_960_f16.py` | `p4_5b_M_adagrad_960_f16` |
| R7 / Fig. R7, M-lr-sqrt-1536, seed 1 / 2 / 3 | M-std-1536 (section 1, d = 1536), the row lr max(1e-2, a/√t), a = 0.08 | `… config/p4_5b_M_lr_sqrt_1536.py` (`_s2.py`, `_s3.py`) | `p4_5b_M_lr_sqrt_1536`, `_s2`, `_s3` |
| R7 / Fig. R7 / E1, M-lr-sqrt-2304-int8, seed 1 / 2 / 3 | M-std-2304 with int8 rows (E1), the row lr max(1e-2, a/√t), a = 0.08 | `… config/p4_5b_M_lr_sqrt_2304_int8.py` (`_s2.py`, `_s3.py`) | `p4_5b_M_lr_sqrt_2304_int8`, `_s2`, `_s3` |
| a record, not in a table: M-std-512 with int8 rows, seed 1 / 2 | M-std-512, the host rows in int8 (nearest rounding) | `… config/p4_4c_M_512_int8.py` (`_s2.py`) | `p4_4c_M_512_int8`, `p4_4c_M_512_int8_s2` |

After each run: `python analysis/p4_swap_by_k.py $KNOWBITS_OUT_ROOT/out/<run key> --classes 10,300` (`swap_by_k.json`, the row swap at
k = 0 … 5). The choice of a among 0.03 / 0.05 / 0.08 by the pre-registered criterion: `python analysis/sqrt_select.py --base <M₀ lowE>
--arms <the three arms> --out sqrt_select.json`. The rows of the d = 960 arms are kept without the 8-bit Adam states (`rows_save_adam = False`).
The tokens per second of M-lr-sqrt-1536, M-lr-sqrt-2304-int8 and A-std-2304 seeds 2–3 were measured under a foreign CPU load on the host and
are not for speed comparisons. M-std-512 with int8 rows ran on the code of its own commit (`source.json`); the training code here differs from it by options
added later, off in these configs.

### Notes

- Tokens per second in the tables are the median of `tokens_per_s` in a run's `log.csv` (`log_summary.json`; the log — in the archive).
- PopQA of the A-std arms in `result.json` was decoded before the repair (answers could start with a new line); M-std arms carry the
  repaired numbers in `popqa_fixed.json`.
- Paths inside `results/*/config.json` are rewritten to `$KNOWBITS_OUT_ROOT` / `$KNOWBITS_DATA_ROOT`; the numbers are untouched.
