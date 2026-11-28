# knowbits — code behind the paper tables

How much knowledge a language model keeps in its weights, and how much a hashed n-gram memory layer can take over.
This repository holds the code and the configurations behind every number in the paper (tables, figures, appendices, the text),
the manifests of the data that were used (no data), and the result files of every run (`results/<run key>/*.json`).

**License.** MIT (`LICENSE`). Parts are derived from nanoGPT (MIT) — `NOTICE`.

**Repository.** https://github.com/lepalba/knowbits

Before publication the author name and address in the history of this repository were replaced by the ones used in the paper; the contents are otherwise unchanged.

**Run logs** are not in git: `log.csv`, `val.csv`, `latent.csv` and `bits.jsonl` of the runs are in the archive
`knowbits-run-logs.tar.gz` attached to the GitHub release of this repository (sha256 `676794e915193d51e23435244d3daab6fac365f9e4d9818b7e7571bb37b8d887`, 11.0 MB;
deterministic tar, every file under `run-logs/<run key>/`); `manifests/run_logs.json` — the sha256 of every file inside. Two kinds of
numbers come from these files: tokens per second (the median of the throughput column of `log.csv`; in the repository as
`results/<run key>/log_summary.json`, which carries the log's sha256 — `python analysis/log_summary.py <dir with log.csv>`), and in R2 the
attention mass / candidate share on the full-name rows at attribute reads (`latent.csv`, column `mass_full_attr`, last eval; in the
repository as `latent_summary.json` with the file's sha256).

**Tables.** `analysis/paper_tables.py` is the only source of Tab. R1–R7; one command rebuilds them from `results/`:

    python analysis/paper_tables.py --root results --layout results --out-dir docs/paper/tables

`tests/test_paper_tables.py` rebuilds them and fails if they differ from the committed `docs/paper/tables/*.md`.

**Reproducibility check.** `scripts/repro_check.sh <run-logs dir>` (one GPU) clones this repository clean, runs the first 300 steps of
A-std-512 and M-std-512 (phase 4c) — `train_p4 --stop_after=301`: the same runs, schedule, data, seeds and memory as the full budget — and
compares the train loss step by step with the saved `log.csv` of the original runs (`analysis/repro_compare.py`; the logs checked against
`manifests/run_logs.json`). Criterion: agreement within bf16 noise — relative divergence ≤ 1e-3 at step 300 and at every logged step of
200–300. Result (`results/repro_check/*.json`): Reproducibility 2026-10-21, commit 2d7efa0 (release item 7), clean clone, 300 steps of the same runs: p4_4c_A_512_repro: rel at step 300 2.05e-03, max rel over 200..300 4.36e-03, step 0 0.00e+00 -> NOT OK (tol 0.001); p4_4c_M_512_repro: rel at step 300 3.85e-04, max rel over 200..300 4.29e-03, step 0 0.00e+00 -> NOT OK (tol 0.001) -> NOT OK.

Release reproduces the original run within GPU kernel non-determinism: release vs. original run — max relative divergence 4.36e-3 on steps 200–300; two identical copies of the original commit (086d94b, seed 1) — 7.04e-3. Divergence is ~1e-6 through step ~30–50 and saturates afterwards. (`results/repro_check/p4_4c_A_512.json`; the copies — `results/repro_check/noise_control/`, with `source.json`.)

Sections are added in order: **1. FineWeb-Edu + bioS (phases 4a / 4c)**; **2. bioS(80K) memory arms (phase 3.5, steps 4, 5)**;
**3. Wikipedia rare facts (phase 4b)**; **4. bioS-RU (step 6)**.

## Environment

Python 3.12, `torch==2.14.0` (CUDA 13.0), one RTX 4090 (24 GB) and 62 GB of host RAM for the runs; every pin is in `pyproject.toml`.

    uv sync
    export KNOWBITS_DATA_ROOT=/path/to/data      # stands, mixes, indexes, tokenizers
    export KNOWBITS_OUT_ROOT=/path/to/runs       # runs go to $KNOWBITS_OUT_ROOT/out/<run key>

All commands run from the repository root. `pytest tests/` — the fast suite; `pytest tests/ -m ""` — with the integration runs.

**Smoke check.** Every training command accepts `--smoke=True`: 50 steps of one sequence each, val on 4 batches, no evaluation and no
checkpoint, written to `out/<run key>_smoke`; without a GPU the memory table behind the host bus moves to the device store (the two are
identical by the identity test). `executables/python/train.py` (section 2) takes the same flag: 50 steps of one sequence, val at the start
and at the end on 4 batches, the bit estimate on 16 people, no checkpoint, on the CPU when there is no GPU. It checks that a command
runs — not its numbers. `scripts/smoke_section<k>.sh` runs all commands of section k this way (and, given finished runs, the
evaluations on scratch copies of them).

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

## 2. bioS(80K): memory arms A / C / C′ / B, the index memory I-sum / I-att / I-att-max, accumulation 5a / 5b (tables R1, R2, R4)

One stand for every arm: bioS(N = 80 000), data seed 1, 50 % of the people get questions in training (QA people), the other 50 % only
biographies (bio-only — recall and κ are measured on them). The backbone of every arm but B is R3′: 2 blocks × 3 passes of a looped
transformer (LoopLM), d = 222, no input injection; 110 760 steps of 262 144 tokens (≈ 3 610 exposures per biography); seeds in the configs
(`seed`, `mem_seed`).

### Stand

    D=$KNOWBITS_DATA_ROOT/bios/N80000_s1
    python data/bios/prepare.py --N=80000 --seed=1 --out=$D                       # people, attributes, BPE 8K tokenizer
    python data/bios/compose_bounded.py --data $D --seed 1 --qa-frac 0.5 --pool 238496016 --tokenize
        # questions on composing two facts + held-out eval_pairs / eval_qa; the pool = 66 102 per epoch × 3 608 epochs (one showing each), ≈ 31 GB
    python data/bios/form_stats.py $D --seed 1 --epochs 3608 --workers 10           # token-type statistics of the training stream -> form_s1.npz
    python data/bios/index_build.py $D --seed 1 --epochs 3608 --workers 12 --form --form-stats $D/form_s1.npz
        # the deterministic index: df of every token 1..3-gram over the training stream, admission k_min 2, df_max 0.02 -> index_s1.npz
    python data/bios/reverse.py $D                                                  # reverse questions (R2, "reverse") -> eval_reverse.jsonl
    # step 5: 20 000 new people of the same world (9 full namesakes of old people kept), the index grown with the same admission
    python data/bios/accum_stand.py $D --n 20000 --people-seed 2 --keep-old-names   # -> ${D}_acc20k_p2h
    python data/bios/index_grow.py $D ${D}_acc20k_p2h --seed 1 --epochs 3600 --workers 8      # -> index_acc_s1.npz
    cp $D/eval_pairs.jsonl ${D}_acc20k_p2h/eval_pairs_old.jsonl; cp $D/eval_qa.jsonl ${D}_acc20k_p2h/eval_qa_old.jsonl

`manifests/bios_N80000_s1.json` — size and sha256 of every file these commands write and the runs read (both stands).

### Runs (one command each; the run key is the directory in `results/`)

| table cell | arm | command | run key |
|---|---|---|---|
| R1, A, seed 1 / 2 / 3 | R3′, no memory | `python executables/python/train.py config/p35_cal36_N80k_s1.py` (`p35_A_N80k_s2.py`, `_s3.py`) | `p35_cal36_N80k_s1`, `p35_A_N80k_s2`, `p35_A_N80k_s3` |
| R1, C, seed 1 / 2 / 3 | R3′ + one row per person (oracle address), read after block 1 of pass 1 | `… config/p35_C_N80k_s1.py` (`_s2`, `_s3`) | `p35_C_N80k_s1`, `_s2`, `_s3` |
| R1, C′, seed 1 / 2 / 3 | as C, read before pass 3 of 4 | `… config/p35_Cp_N80k_s1.py` (`_s2`, `_s3`) | `p35_Cp_N80k_s1`, `_s2`, `_s3` |
| R1, B | R3′ at d = 512, no memory (the parameter control) | `… config/p35_B_N80k_s1.py` | `p35_B_N80k_s1` |
| R2, I-sum, seed 1 / 2 / 3 | R3′ + index memory: the sum of the rows of all causal candidates | `… config/s4_Isum_N80k_s1.py` (`_s2`, `_s3`) | `s4_Isum_N80k_s1`, `_s2`, `_s3` |
| R2, I-att | the same rows, attention over the candidates | `… config/s4_Iatt_N80k_s1.py` | `s4_Iatt_N80k_s1` |
| R2, I-att-max | I-att over the maximal entity n-grams only | `… config/s4_Iattmax_N80k_s1.py` | `s4_Iattmax_N80k_s1` |
| R4, 5a | from I-sum s1: only the new rows learn | `… config/s5a_acc_Isum_N80k_s1.py` | `s5a_acc_Isum_N80k_s1` |
| R4, 5b | from I-sum s1: all rows learn, the reader frozen | `… config/s5b_acc_Isum_N80k_s1.py` | `s5b_acc_Isum_N80k_s1` |

5a / 5b load `$KNOWBITS_OUT_ROOT/out/s4_Isum_N80k_s1/ckpt.pt` (`accum_from`) and read the accumulation stand; everything but the rows is
frozen, the stream is the new people's biographies only (3 600 exposures). The run of arm A seed 1 is the 80K point of the recall(N)
calibration, hence its key; its `result.json` is the one with κ by T (the arm-A row of R1).

### Evaluations after a run (each writes a json into the run directory; `result.json` gathers them)

    R=$KNOWBITS_OUT_ROOT/out/<run key>
    python eval/compose.py $R --data $D --set eval_pairs; python eval/compose.py $R --data $D --set eval_qa   # κ bio-only, κ QA -> compose.json
    python eval/by_passes.py $R --data $D                  # κ and recall at T = 1..4 (C′: --passes 1 2 3 4 5) -> by_passes.json
    python analysis/gpu_resident.py $R                     # the GPU-resident column, the memory apart -> gpu_resident.json
    # arms with a person memory (C, C′):
    python eval/swap_address.py $R --data $D               # the address swap: address / text / other / invalid -> swap_address.json
    python eval/swap_row_bio.py $R --data $D               # the row swap on biographies -> swap_row_bio.json
    # arms with memory (C, C′, I-*): query invariance on the ¼ ½ ¾ snapshots and the end; hidden-state acc@1 by pass
    python eval/invariance.py $R --data $D --ckpts ckpt_iter28000.pt ckpt_iter55500.pt ckpt_iter83000.pt ckpt.pt
    python eval/diag_step3.py $R --data $D
    # index arms (I-*): the swap of the full-name row (bio / questions), reverse questions
    python eval/swap_index_row.py $R --data $D; python eval/reverse_q.py $R --data $D
    python analysis/p35_result.py $R $R/result.json [--ref $KNOWBITS_OUT_ROOT/out/p35_cal36_N80k_s1 …/p35_A_N80k_s2 …/p35_A_N80k_s3]
        # one file per run: params, GPU-resident, FLOP/token against R3′, recall (worst attribute), κ, κ QA, κ by T, swap, bits per
        # person and per parameter; --ref (memory arms) -- bits per memory parameter against the three A runs
    python analysis/s4_verdict.py ...                      # I-sum ×3 against C ×3: the revision rule max(2·sd_pooled·√(1/n₁+1/n₂), 1 pp)
    # 5a / 5b (B=$KNOWBITS_OUT_ROOT/out/s4_Isum_N80k_s1, ND=${D}_acc20k_p2h):
    for s in eval_pairs eval_pairs_old eval_qa_old; do python eval/compose.py $R --data $ND --set $s; done
    python eval/accum_check.py $R --base $B --old-data $D --new-data $ND          # bitwise frozen weights, old recall before / after
    python eval/accum_exact.py $R --base $B --old-data $D --new-data $ND --variant a   # (5b: --variant b)
    python eval/accum_groups.py $R --base $B --old-data $D --new-data $ND        # 5b: which rows carry the forgetting (V / N groups)
    python analysis/s5_result.py $R $B $R/result.json

`results/<run key>/` holds `result.json`, the run's `config.json` and the json of every evaluation above; `val.csv`, `bits.jsonl` and
`latent.csv` (memory arms: the gate and the mass by row class at every eval) are in the run-logs archive; `log.csv` of these runs is not
published (no number of R1, R2, R4 comes from it).

### Calibration recall(N) without memory (Fig. R1)

Arm A (R3′, no memory, one seed) on bioS(N), two editions: E = 1 000 exposures per biography (stopped after 40K — the extraction
circuit is not learned) and E ≈ 3 610 (the steps of the 20K stand scaled with N); the 20K point of the second edition is R3′ ×3 of the
phase-3 revision.

    python data/bios/prepare.py --N=20000 --seed=1 --out=$KNOWBITS_DATA_ROOT/bios/N20000_s1
    python data/bios/compose.py --data $KNOWBITS_DATA_ROOT/bios/N20000_s1 --seed 1 --qa-frac 0.5 --pool 50000000 --tokenize
    python data/bios/prepare.py --N=40000 --seed=1 --out=$KNOWBITS_DATA_ROOT/bios/N40000_s1
    python data/bios/compose_bounded.py --data $KNOWBITS_DATA_ROOT/bios/N40000_s1 --seed 1 --qa-frac 0.5 --pool 119446314 --tokenize   # E ≈ 3 610
        # the E = 1 000 run read the pool of 33 051 000 (= 33 051 per epoch × 1 000): --pool 33051000. The pool generator draws in chunks
        # whose size depends on what is left, so the tail of the short pool is not a prefix of the long one; the short pool's files no
        # longer exist and have no hashes. The 80K stand is the one above.

| point | command | run key |
|---|---|---|
| E = 1 000, N = 20K / 40K | `python executables/python/train.py config/p35_cal_N20k_s1.py` / `config/p35_cal_N40k_s1.py` | `p35_cal_N20k_s1`, `p35_cal_N40k_s1` |
| E ≈ 3 610, N = 20K (R3′, seed 1 / 2 / 3) | `… config/rv_R3p_s1_lr1.5e-3.py` (`s2`, `s3`) | `rv_R3p_s1_lr1.5e-3`, `_s2_`, `_s3_` |
| E ≈ 3 610, N = 40K / 80K | `… config/p35_cal36_N40k_s1.py` / `config/p35_cal36_N80k_s1.py` | `p35_cal36_N40k_s1`, `p35_cal36_N80k_s1` |

Evaluations as above (`eval/compose.py`, `analysis/gpu_resident.py`, `analysis/p35_result.py`; R3′ also `eval/by_passes.py`,
`eval/diag_step3.py`). The `result.json` of the three R3′ runs was assembled for this repository by `analysis/p35_result.py` from the
files the runs left (no new evaluation). `manifests/bios_N20000_N40000.json` — sha256 of the 20K and 40K stands.

### The loop against dense backbones at equal parameters (Tab. C1)

bioS(20K) (the stand above), 27 690 steps of 262 144 tokens, the backbone of about 1.2M parameters as a dense stack or as a looped block; the looped R3′ arms are
the 20K point of the calibration above.

| arm | command | run key |
|---|---|---|
| dense, 6 layers, d = 128 (phase-3 revision, A), seed 1 / 2 / 3 | `python executables/python/train.py config/p3c_A_s1.py` (`p3c_A_s2.py`, `p3c_A_s3.py`) | `p3c_A_s1`, `p3c_A_s2`, `p3c_A_s3` |
| dense, 6 layers, d = 128 (R1), seed 4 | `… config/rv_R1_s4.py` | `rv_R1_s4` |
| dense, 3 layers, d = 182 (R2′), seed 1 / 2 / 3 | `… config/rv_R2p_s1.py` (`_s2`, `_s3`) | `rv_R2p_s1`, `rv_R2p_s2`, `rv_R2p_s3` |
| looped, 2 blocks × 3 passes, d = 222 (R3′), seed 1 / 2 / 3 | `… config/rv_R3p_s1_lr1.5e-3.py` (`s2`, `s3`) | `rv_R3p_s1_lr1.5e-3`, `_s2_`, `_s3_` |

### Further measurements on these runs (paper text, appendix)

    # the latent-address pre-checks D / D′ (C8): arm A s1–s3 at 80K and R3′ ×3 at 20K ("warm") -> precheck_d.json, precheck_d_v2.json,
    # precheck_dprime.json
    python eval/precheck_d.py $R --data $D                  # D v1: W_q by InfoNCE, positives -- random attributes of two biographies
    python eval/precheck_d.py $R --data $D --variant 2      # D v2: positives and negatives -- the same attribute
    python eval/precheck_dprime.py $R --data $D             # D′: random W_q and K, softmax over the top 32, τ ∈ {0.02, 0.05}
    python eval/quant_rows.py $R --data $D                  # C s1–s3: the rows at int8 / int4 without retraining -> quant_rows.json (§6)
    python eval/route_by_form.py $R --data $D; python eval/route_cos.py $R --data $D   # I-att, I-att-max: routing by form -> route_*.json
    python eval/aliases.py $R --data $D                     # I-sum s1, step 4′: aliases and homonyms without training -> aliases.json

### Runs not reported in the paper (referenced by Table A1)

Their expectations and outcomes are rows of Table A1 (`docs/paper/tables/A1.md`); the runs are kept here so that every row can be traced to its files.

| run | what | Tab. A1 | results |
|---|---|---|---|
| p4b_nq: A-std-nq, M-std-al-nq | the 4b arms on the 4b corpus without the QA documents (their tokens replaced by Wikipedia text of the same sample); κ-real@64 by bucket in the question and the cloze form, the citizenship also on the entities with an unchanged attestation (`analysis/p4b_eval.py --p27-same`) — the format control | 538–542 | `results/p4b_A_std_nq/`, `results/p4b_M_std_al_nq/`, `results/p4b_nq_build/` (the stand) |
| M-std-cache | M-std (4a) with the df admission replaced by an online admission (count-min sketch, a temporary table, promotion at k_min, eviction); the composition of the promoted keys against the df table (`analysis/p4_cache_compose.py`), the share of the entities whose name row was evicted before promotion (`analysis/p4_cache_evicted.py`), the host update per step (`analysis/host_rows.py`, also in Tab. R8) | 551–554 | `results/p4_M_std_cache/`, `results/cache_check/host_rows.json` |

The code of the online admission and of the p4b_nq stand build is not in this repository (see `source.json` of each directory); the record scripts above run on the files of a run.

## 3. Wikipedia rare facts: A-std / M-std-al / M-std-al-wm (phase 4b, table R5)

The stand: ≈ 1B tokens of English Wikipedia articles of people (P31 = Q5 with an en.wikipedia article) in a 16K BPE tokenizer, one epoch,
context 1024; a held-out 10M-token Wikipedia slice for val. Facts: year of birth (P569), place of birth (P19), citizenship (P27),
occupation (P106) — **attested** facts only (the value's label or one of its aliases occurs in the entity's own article). Name forms of an
entity: the Wikidata label (else the article title without its disambiguation), Wikidata aliases, redirect titles. `N_fact(a)` — the
number of documents in which a form of the entity and the value of a occur within 128 tokens; buckets by `N_fact`: 1 / 2–3 / 4+.
Attested entities are split in half, stratified by bucket and attribute: QA entities get 3 "question → answer" documents per attribute
in the stream, test entities appear only through text. The backbone and budget of every arm are A-std of section 1 (12 layers, d = 960).

### Data (no data in the repository; versions, sizes and sha256 — `manifests/phase4b.json`)

    scripts/p4b_fetch.sh        # Wikidata TSV (QLever SPARQL, fetched 2026-10-15), enwiki redirect + page (dump of 2026-10-08),
                                # HF wikimedia/wikipedia 20231101.en (revision b04c8d1c…)
    scripts/p4b_build.sh 16     # the stand: scan, bpe, select, tokenize, forms, count, split, index, alias, r3, cand, tables, causal

The Wikidata part was fetched from a live SPARQL endpoint, not from a versioned dump: a fetch today gives a later snapshot. The manifest
keeps the sha256 of the TSVs that were used, of every intermediate product of the build (`forms.json`, `counts.pkl`, `split.json`, …),
of the mix (`train.bin`, `val.bin`, `docs.npz`) and of the indexes, so a copy of the inputs can be checked file by file. The admission
rules of the index (entity keys by mentions ≥ 2, limit 12M rows, the ladder (2, 4) → (2, 8) → (2, 16) → (2, 32) → (3, 32)) and the label
rule are the code's defaults. `results/p4b_build/` — the stand's tables (`tables.json`: attested facts by attribute, bucket sizes, test /
QA entities per bucket; `bins.json`: the merged buckets), the index and alias-table summaries, `causal.json`.

### Runs (one command each; the run key is the directory in `results/`)

| table cell | arm | command | run key |
|---|---|---|---|
| R5, A-std | no memory | `python executables/python/train_p4.py config/p4b_A_std.py` | `p4b_A_std` |
| R5, M-std-al | M-std + the alias table: the rows of all unambiguous forms of an entity's full name are read as one row | `… config/p4b_M_std_al.py` | `p4b_M_std_al` |
| R5, M-std-al-wm | M-std-al, the gradient into the sum of rows masked (1 on entity keys, digits and words outside the top 8 000; else 0.02); W_o, the gate and the backbone get the full gradient | `… config/p4b_M_std_al_wm.py` | `p4b_M_std_al_wm` |

One seed per arm. `config/p4b_M_std.py` is the base of M-std-al (M-std without aliases) and was not run. Before M-std-al the identity of
the host bus and the card with the 4b keys and the alias table was checked on a small index:

    python bench/p4b_alias_gate.py --build $KNOWBITS_DATA_ROOT/phase4b --out $KNOWBITS_OUT_ROOT/p4b_alias_gate.json   # -> results/p4b_build/

**A recorded error, not in the tables.** Arm M-std-al-w masked the gradient of the whole memory output α·W_o·e instead of the sum of
rows; val got worse by 0.258 nat and every expectation failed. It is kept in the paper as an implementation error (the reader's gradient —
W_o, the gate, the backbone through the gate — must not be masked); its config and results are not in this repository. M-std-al-wm is the
corrected arm.

### Evaluations after a run

    B=$KNOWBITS_DATA_ROOT/phase4b; R=$KNOWBITS_OUT_ROOT/out/<run key>
    python analysis/p4b_eval.py $R --build $B --records         # κ-real@64 by bucket of N_fact (main) and N_ent, test and QA entities;
                                                                 # 1 000 queries per (attribute, bucket), 63 distractors by frequency, chance 1/64;
                                                                 # the row swap (memory arms); records by name form and cloze -> p4b_eval.json
    python analysis/p4b_eval.py $R --build $B --swap-part qa     # M-std-al: the row swap on the QA entities -> p4b_swap_qa.json
    # diagnostics of section 5.8, memory arm against A-std:
    python analysis/p4b_row_stats.py $R --build $B               # (а) rows of the full labels by bucket: Adam updates, norms -> row_stats.json
    python analysis/p4b_strata.py $KNOWBITS_OUT_ROOT/out/p4b_A_std $R --build $B      # (г) κ-real@64 by strata of the label row -> strata.json
    python analysis/p4b_causal.py --build $B --strata $R/strata.json                 # (д) N_fact counted causally -> causal.json
    python analysis/p4b_value_diff.py $KNOWBITS_OUT_ROOT/out/p4b_A_std $R --build $B  # (е) Δ loss by token class -> value_diff.json

val (Wikipedia) and PopQA are in `result.json` (`val_loss`, `popqa.accuracy`), tokens per second — the median of `tokens_per_s` in
`log.csv` (`log_summary.json`; the log — in the archive). `analysis/p4b_tables.py` writes the stand's tables before any run; `analysis/p4b_launch_check.py` checked the launch
conditions of A-std by machine (`results/p4b_build/p4b_A_std_conditions.json`).

### Three seeds, the oracle admission and the gate off (phase 5b)

Seeds 2–3 of A-std and M-std-al and seeds 1–3 of M-rec-wiki-oracle; every evaluation also writes the outcome of every κ-real@64 query
(`--per-query` → `p4b_eval_per_query.json`; the aggregates are byte for byte those without it).

**M-rec-wiki-oracle** is M-std-al on an ORACLE index — the built index plus a row for the full label of every test / QA entity that has
none (the stand's list of entities is used for the admission: an upper bound) — with its alias table rebuilt on the new codes, and the
row lr max(1e-2, 0.08/√t) of the row step. The index (summaries — `results/p4b_index_oracle/`):

    python analysis/p4b_entity_admission.py $B --out $KNOWBITS_OUT_ROOT/out/p4b_entity_admission.json \
        --per-entity $KNOWBITS_OUT_ROOT/out/p4b_entity_admission_per_entity.json
    python data/phase4b/oracle_index.py $B --per-entity $KNOWBITS_OUT_ROOT/out/p4b_entity_admission_per_entity.json
    # -> $B/mix/index_r1_oracle.npz, index_alias_oracle.npz (+ .json)

| arm | command | run key |
|---|---|---|
| A-std, seed 2 / 3 | `python executables/python/train_p4.py config/p4b_A_std_s2.py` (`_s3.py`) | `p4b_A_std_s2`, `_s3` |
| M-std-al, seed 2 / 3 | `… config/p4b_M_std_al_s2.py` (`_s3.py`) | `p4b_M_std_al_s2`, `_s3` |
| M-rec-wiki-oracle, seed 1 / 2 / 3 | `… config/p4b_M_rec_wiki_oracle_sqrt.py` (`_s2.py`, `_s3.py`) | `p4b_M_rec_wiki_oracle_sqrt`, `_s2`, `_s3` |

Seed k sets `seed = k` and, for the memory arms, `mem_seed = 1234 + k`; nothing else changes (`tests/test_configs_4c.py`). After each run:

    python analysis/p4b_eval.py $R --build $B --records --per-query
    # the subgroups of the queries by the full label of the entity (i) in the built index, (ii) added by the oracle (df ≥ 1 in the articles;
    # df = 1 apart), (iii) no key, (iv) QA entities with the key in their QA documents only -- the arm and the bases of the same seed:
    python analysis/p4b_oracle_subgroups.py --build $B --per-entity $KNOWBITS_OUT_ROOT/out/p4b_entity_admission_per_entity.json \
        --arm $KNOWBITS_OUT_ROOT/out/p4b_M_rec_wiki_oracle_sqrt_s<k>/p4b_eval_per_query.json \
        --base A=$KNOWBITS_OUT_ROOT/out/p4b_A_std_s<k>/p4b_eval_per_query.json --base Mal=$KNOWBITS_OUT_ROOT/out/p4b_M_std_al_s<k>/p4b_eval_per_query.json \
        --row-t $KNOWBITS_OUT_ROOT/out/p4b_M_rec_wiki_oracle_sqrt_s<k>/row_t.npy --out subgroups.json

**The gate off at evaluation** (M-rec-wiki-oracle seed 1): the memory's contribution scaled by s before the gate and W_o (`memory.eval_scale`;
s = 0 — the rows do not reach the residual; s = 1 reproduces `p4b_eval.json` byte for byte, `tests/test_p4b_build.py`):

    python analysis/p4b_eval_gate_off.py $R --eval-scale 0 --build $B --records --per-query --suffix _gateoff

The bases of seed 1 (the runs of `results/p4b_A_std`, `results/p4b_M_std_al`, kept as they were) were evaluated again with the outcome of every
query (`p4b_eval.py --records --per-query --suffix _pq`) — `results/p4b_A_std_pq/`, `results/p4b_M_std_al_pq/`: their aggregates
(`p4b_eval_pq.json`) are byte for byte the `p4b_eval.json` of the runs. M-std-al seed 1 with the gate off — `results/p4b_M_std_al_gate_off/`.
These are the inputs of the subgroups of M-rec-wiki-oracle seed 1 and of its gate-off comparison; each `source.json` names the run, its
commit and the sha256 of its checkpoint.

**The identity of the code and its spread** (a record): 200 steps of the full run (`--stop_after=200 --log_every=1`; `train_p4` appends
`_repro` to the run directory) of A-std and M-std-al with the config and seed of seed 1 on the code of this release, and three more of A-std
(`--out_dir=out/p4b_A_std_spread<k>`); `results/p4b_code_identity/` compares step 0 and the mean loss of steps 190–199 with the runs of
seed 1 (step 0 equal; the value of seed 1 lies inside the spread of the four repeats).

## 4. bioS-RU: facts across languages, RU-0 / RU-5 / RU-25 (step 6, table R7)

The stand of section 2 (the same world and people, data seed 1; the generator untouched) rendered in two languages. Every person gets a
language class — EN (English biographies only), RU (Russian only), BI (both); `f` is the share of BI people (RU-25: EN / RU / BI =
0.375 / 0.375 / 0.25, stratified by QA / bio-only). Russian names and values come from fixed dictionaries (`data/bios_ru/data/`: the first
names with their grammatical gender, the transliteration of middle and last names, the values) and are declined by rule. One joint BPE
(8K) for both languages. Keys R1: word n-grams of a lexicon with an alias table (every Russian form of a name word reads the row of its
English form); the reader is I-sum of section 2 unchanged; R3′, T = 3, 3 600 exposures. κ-within — a person asked in its own language,
κ-cross — an EN person asked in Russian (EN→RU) and an RU person asked in English (RU→EN); the gate of the step: κ-cross ≥ 0.8 × κ-within,
judged by the revision rule `analysis/s4_verdict.pooled_threshold` at n = 3.

### Stand

    D=$KNOWBITS_DATA_ROOT/bios/N80000_s1                        # section 2
    python data/bios_ru/stand.py tokenizer $D                   # the joint EN + RU BPE 8K -> ${D}_rutok.json
    python data/bios_ru/stand.py build $D --f 0                 # -> ${D}_ru00     (and --f 0.05 -> _ru05, --f 0.25 -> _ru25)
    python data/bios_ru/index_r1.py ${D}_ru25 --seed 1 --epochs 3600 --workers 8 --df-max-rule language     # the same for _ru00, _ru05
        # lexicon, df of every word n-gram over the training stream, admission k_min 2, df ≤ 0.02 · N_docs(the key's language) -> index_r1_s1.npz

The dictionaries in `data/bios_ru/data/` were written once by `python data/bios_ru/build_dicts.py --seed 1` from the world of seed 1 and
the rule files `translit.json`, `suffixes.json`; they are inputs now. `manifests/bios_ru.json` — size and sha256 of every file of the three
stands and of the joint tokenizer. The df threshold by language (not by all documents) is the one correction of the admission recorded
before the runs; `--df-max-rule language` is not the code's default and must be given.

### Runs (one command each; the run key is the directory in `results/`)

| table cell | arm | command | run key |
|---|---|---|---|
| R7, RU-25, seed 1 / 2 / 3 | f = 0.25 | `python executables/python/train.py config/s6_RU25_N80k_s1.py` (`_s2`, `_s3`) | `s6_RU25_N80k_s1`, `_s2`, `_s3` |
| Fig. R3, f-curve | f = 0 / 0.05 | `… config/s6_RU0_N80k_s1.py` / `config/s6_RU5_N80k_s1.py` | `s6_RU0_N80k_s1`, `s6_RU5_N80k_s1` |

### Evaluations after a run

    R=$KNOWBITS_OUT_ROOT/out/<run key>; S=${D}_ru25      # (_ru00 / _ru05 for RU-0 / RU-5)
    python data/bios_ru/eval_ru.py $R --data $S                     # κ within EN / RU, cross EN→RU / RU→EN, BI, QA; recall by language -> eval_ru.json
    for T in 1 2 4; do python data/bios_ru/eval_ru.py $R --data $S --loop-iters $T --no-recall; done   # κ at T ≠ 3 (appendix C: T = 4)
    python data/bios_ru/eval_rows.py $R --data $S                   # the row swap by language (all 6 name rows / the full name), the flexion
                                                                     # record -> eval_rows.json
    python data/bios_ru/eval_lang.py $R --data $S                   # "the wrong language": answers in the other language -> eval_lang.json
    python analysis/gpu_resident.py $R
    python analysis/s4_verdict.py ...                               # the gate at n = 3: max(2·sd_pooled·√(1/3 + 1/3), 1 pp)

RU-25 seed 1: its row swap is `eval_rows_swap.json` (`eval_rows.py --no-flexion --out-name eval_rows_swap.json`); the first swap of that
run had a defect (fixed and validated against the step-4 swap of I-sum s1 before any other run) and is not included. `results/<run key>/`
holds `config.json` and the json of the evaluations above (`eval_ru.json` carries T = 1, 2, 4 under `ckpt.pt_loop<T>`); `val.csv`,
`bits.jsonl`, `latent.csv` — in the run-logs archive, and `log.csv` for RU-25 s1–s3 (tokens per second: `log_summary.json`).

Key function, shared space and the swap diagnostics (§5.6, appendix D):

    python data/bios_ru/eval_keys.py $R --data $S           # the key ladder: typos (R1 / R3) and flexion -> eval_keys.json
    python data/bios_ru/eval_cos.py $R --data $S            # the name state in English vs Russian: cos same / other, acc@1 -> eval_cos.json
    python data/bios_ru/diag_swap.py $R --data $S           # RU-25 s1: the read vector after the swap, rows of every case -> diag_swap.json
    python data/bios_ru/stem_table.py $D                    # the stem-miss table before the runs -> data/bios_ru/data/stem_table.json

The oracle alias table of step 6 (every Russian form of a name word reads the row of its English form; values by word alignment) is built
by `data/bios_ru/index_r1.py` into the index file; its summary — aliases by class, conflicting ones dropped, the admission table — is
`results/stands/N80000_s1_ru<f>/index_r1_s1.json`.

## Contributing

- `main` is protected: changes land only through pull requests reviewed by the owner (Alexey A. Belyakov, @Truely802; `.github/CODEOWNERS`).
- The bioS generator (`data/bios/`, `data/phase4/stand.py`), the κ evaluator (`analysis/p3_gate.py`, `eval/compose.py`, `eval/kappa_real.py`,
  `data/phase4/evaluate.py`) and `results/` are not changed by any pull request. This is a rule of the project: the numbers of the paper are
  computed by these files or stored there.
- New runs are added only as a numbered release item, each with `results/<run key>/source.json` (the run directory, the commit, the dates and
  the sha256 of the log). Directories of `results/` added before this rule carry no `source.json` (their provenance is given in the sections
  above): `p35_A_N80k_s2`, `p35_A_N80k_s3`, `p35_B_N80k_s1`, `p35_C_N80k_s1`, `p35_C_N80k_s2`, `p35_C_N80k_s3`, `p35_Cp_N80k_s1`, `p35_Cp_N80k_s2`, `p35_Cp_N80k_s3`, `p35_cal36_N40k_s1`, `p35_cal36_N80k_s1`, `p35_cal_N20k_s1`, `p35_cal_N40k_s1`, `p4_4c_A_1536`, `p4_4c_A_512`, `p4_4c_M_512`, `p4_A_std`, `p4_A_std_s2`, `p4_A_std_s3`, `p4_A_std_text`, `p4_A_std_text750`, `p4_M_std_s2`, `p4_M_std_s3`, `p4b_A_std`, `p4b_M_std_al`, `p4b_M_std_al_wm`, `p4b_build`, `repro_check`, `rv_R3p_s1_lr1.5e-3`, `rv_R3p_s2_lr1.5e-3`, `rv_R3p_s3_lr1.5e-3`, `s4_Iatt_N80k_s1`, `s4_Iattmax_N80k_s1`, `s4_Isum_N80k_s1`, `s4_Isum_N80k_s2`, `s4_Isum_N80k_s3`, `s5a_acc_Isum_N80k_s1`, `s5b_acc_Isum_N80k_s1`, `s6_RU0_N80k_s1`, `s6_RU25_N80k_s1`, `s6_RU25_N80k_s2`, `s6_RU25_N80k_s3`, `s6_RU5_N80k_s1`, `stands`.
