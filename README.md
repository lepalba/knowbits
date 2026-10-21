# knowbits — code behind the paper tables

How much knowledge a language model keeps in its weights, and how much a hashed n-gram memory layer can take over.
This repository holds only the code and the configurations that produce a number in the paper tables, the manifests of the
data that were used (no data), and the result files of every run in the tables (`results/`).

Sections are added in order: **1. FineWeb-Edu + bioS (phases 4a / 4c)** — this commit; 2. bioS memory arms (steps 3.5 – 5);
3. Wikipedia rare facts (phase 4b); 4. bioS-RU (step 6).

## Environment

Python 3.12, `torch==2.14.0` (CUDA 13.0), one RTX 4090 (24 GB) and 62 GB of host RAM for the runs; every pin is in `pyproject.toml`.

    uv sync
    export KNOWBITS_DATA_ROOT=/path/to/data      # stands, mixes, indexes, tokenizers
    export KNOWBITS_OUT_ROOT=/path/to/runs       # runs go to $KNOWBITS_OUT_ROOT/out/<run key>

All commands run from the repository root. `pytest tests/` — the fast suite; `pytest tests/ -m ""` — with the integration runs.

**Smoke check.** Every training command accepts `--smoke=True`: 50 steps of one sequence each, val on 4 batches, no evaluation and no
checkpoint, written to `out/<run key>_smoke`; without a GPU the memory table behind the host bus moves to the device store (the two are
identical by the identity test). It checks that a command runs — not its numbers. `scripts/smoke_section1.sh` runs all section-1 commands this way (and, given two finished
runs, the κ-real@64 pre-check on a scratch copy of them).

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
| R3 unloading, text only 1.07B | `python executables/python/train_p4.py config/p4_A_std_text.py` | `p4_A_std_text` |
| R3 unloading, text only 750M ×1.43 | `python executables/python/train_p4.py config/p4_A_std_text750.py` | `p4_A_std_text750` |

Seeds are fixed in the configs (`seed`, `mem_seed`). M-std keeps its table (5.08M rows × d, bf16, 8-bit Adam) on the host: ≈ 20 GB of RAM
at d = 960, ≈ 31 GB at d = 1536. κ by exposure class E, recall, the row swap, val and PopQA are computed at the end of a run into
`result.json` (`by_class[E].kappa`, `by_class[E].recall.mean`, `by_class[E].swap`, `val_loss`, `popqa`).

### Evaluations after a run

    python analysis/p4b_kreal_precheck.py $KNOWBITS_OUT_ROOT/out/p4_A_std $KNOWBITS_OUT_ROOT/out/p4_M_std --k 64 --queries 1000 --pairs 0
        # κ-real@64 and greedy extraction on bioS (pre-check of the measure) -> out/p4_M_std/kreal_precheck_k64.json
    python analysis/p4_popqa_format.py $KNOWBITS_OUT_ROOT/out/p4_M_std $KNOWBITS_OUT_ROOT/out/p4_M_std_s2 $KNOWBITS_OUT_ROOT/out/p4_M_std_s3 --fixed
        # PopQA with the repaired decoding (the first new token never blank) -> popqa_fixed.json
    python analysis/p4_swap_by_k.py $KNOWBITS_OUT_ROOT/out/p4_4c_M_512      # row swap by the position k of the attribute -> swap_by_k.json
    python analysis/s4_verdict.py ...                                          # the revision rule: max(2·sd_pooled·√(1/n₁+1/n₂), 1 pp)

### Notes

- Tokens per second in the tables are the median of `tokens_per_s` in a run's `log.csv`.
- PopQA of the A-std arms in `result.json` was decoded before the repair (answers could start with a new line); M-std arms carry the
  repaired numbers in `popqa_fixed.json`.
- Paths inside `results/*/config.json` are rewritten to `$KNOWBITS_OUT_ROOT` / `$KNOWBITS_DATA_ROOT`; the numbers are untouched.
