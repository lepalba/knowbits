# Reproducing the paper

One guide per stand; the sections of each guide are referred to by their number elsewhere (for example, "section 2").

1. [FineWeb-Edu + bioS: A-std / M-std at d = 512 / 960 / 1536 (tables R3, R6)](1_text.md)
2. [bioS(80K): memory arms A / C / C′ / B, the index memory I-sum / I-att / I-att-max, accumulation 5a / 5b (tables R1, R2, R4)](2_bios.md)
3. [Wikipedia rare facts: A-std / M-std-al / M-std-al-wm (phase 4b, table R5)](3_wikipedia.md)
4. [bioS-RU: facts across languages, RU-0 / RU-5 / RU-25 (step 6, table R7)](4_bios_ru.md)

The map from every table and figure of the paper to its runs and to the guide with their commands: [`docs/PAPER_MAP.md`](../PAPER_MAP.md).
The reproducibility check on a clean clone: [`docs/REPRODUCIBILITY.md`](../REPRODUCIBILITY.md).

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
