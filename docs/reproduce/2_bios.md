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
