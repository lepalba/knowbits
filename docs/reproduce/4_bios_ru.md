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
