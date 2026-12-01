# knowbits

Code, run records and analysis scripts for the paper

> **Memory Layers with a Deterministic Index: Learning Rare Facts in Ten Exposures, Outside the Weights**
> Alexey A. Belyakov, 2026

## What this is

A memory layer for transformer language models whose rows are addressed by a deterministic function of the
tokens: word n-grams, admitted by document frequency and mapped to rows through an exact table. Because the
address is known before the forward pass, the table and its optimizer state stay in host memory during
training, and a row receives gradient only from documents about its own key.

The paper measures how many times a fact must be seen before each store holds it. Transfer accuracy at ten
exposures of a fact, on one billion tokens of FineWeb-Edu with planted biographies, 12-layer backbones:

| backbone | dense | memory, constant row step | memory, row step |
|---|---|---|---|
| 38M | 4.1 | 66.5 (four runs) | 86.4 |
| 133M | 30.7 | 77.0 | 94.3 |
| 340M | 62.5 | 80.5 | 95.4 |
| 760M | 77.1 | 76.9 (one seed) | 91.5 |

Three seeds unless marked. The effect requires the fact to be stated in a regular form: on Wikipedia prose,
where a fact is stated once, the memory layer does not help. Everything ran on one RTX 4090.

## What is in the repository

| path | contents |
|---|---|
| `model.py`, `memory.py`, `memory_bus.py` | the backbone (a fork of nanoGPT), the memory layer, the table and its optimizer on the host |
| `textindex.py`, `wordkeys.py` | the deterministic index: keys, admission, the reading window |
| `config/` | the configurations of the runs |
| `data/` | generators of the stands and data preparation; no data is stored here, `manifests/` lists versions, sizes and checksums |
| `eval/`, `analysis/` | evaluators and the scripts that build the tables of the paper |
| `results/` | the record of every run the paper reports |
| `docs/` | reproduction guides, the map from the paper to this repository, pre-registration tables |
| `tests/` | the test suite; it rebuilds the paper tables from `results/` and fails if they differ |

## Quick start

Python 3.12 and the pinned packages of `pyproject.toml`:

    uv sync
    export KNOWBITS_DATA_ROOT=/path/to/data
    export KNOWBITS_OUT_ROOT=/path/to/runs
    uv run pytest tests/

Every training command accepts `--smoke=True`: a 50-step run that checks that the command works. It does not reproduce any number of the paper. The runs of the paper need one 24 GB GPU and 62 GB of host memory.

## Reproducing the paper

- `docs/PAPER_MAP.md` maps every table and figure of the paper to the runs behind it and to the guide that
  gives their commands.
- `docs/reproduce/` has one guide per stand: real text with planted biographies, synthetic biographies,
  Wikipedia, and biographies across languages. Each run is one command.
- The tables and figures are rebuilt from `results/` without retraining:

      python analysis/paper_tables.py --root results --layout results --out-dir docs/paper/tables
      python paper/figures/make_figures.py --results results

- `docs/REPRODUCIBILITY.md` reports a check on a clean clone: the first 300 steps of two runs agree with the
  original logs within the non-determinism of the GPU kernels, measured on two copies of the same commit.

Run logs are not in git. They are in the archive `knowbits-run-logs.tar.gz` attached to the release
`arxiv-v1`; `manifests/run_logs.json` holds the checksum of every file in it.

## Pre-registration

Expectations and decision gates were written down before the runs. `docs/paper/tables/A1.md` lists the expectations of the project against their outcomes, including the ones that failed (the earliest phases as summary rows); `A1_paper.md` is the subset
for the stands reported in the paper; `A2.md` lists the deviations from the specifications recorded in the project journal, the coding agent's and the author's. The project journal itself is not in this repository.

## History

Before publication the author name and address in the history of this repository were replaced by the ones
used in the paper; the contents are otherwise unchanged.

## Citation

    @misc{belyakov2026memory,
      title  = {Memory Layers with a Deterministic Index: Learning Rare Facts in Ten Exposures, Outside the Weights},
      author = {Belyakov, Alexey A.},
      year   = {2026},
      note   = {Preprint}
    }

## License

MIT, see `LICENSE`. Parts are derived from nanoGPT (MIT), see `NOTICE`.
