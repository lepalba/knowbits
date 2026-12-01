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
