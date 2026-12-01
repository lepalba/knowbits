# The paper and this repository

Every table and figure of the paper: its number and page in the paper, the internal name (the file of `paper/tables/` or
`paper/figures/`), the run keys (directories of `results/`) and the guide in `docs/reproduce/` that gives the commands of each run.
Written by `python analysis/paper_map.py --paper <the paper sources, built>`; the run keys of a table are those of its trace in
`docs/paper/tables/`, those of a figure are the run directories `paper/figures/make_figures.py` reads. The tables are rebuilt from
`results/` by `analysis/paper_tables.py`, the figures by `paper/figures/make_figures.py`.

## Figure 1 — M1 (page 5)

Source: a diagram.

No runs.

## Figure 2 — R2 (page 10)

Source: `paper/figures/make_figures.py` (fig_r2).

| guide | run keys |
|---|---|
| [`docs/reproduce/1_text.md`](reproduce/1_text.md) | `p4_A_std`, `p4_A_std_s2`, `p4_A_std_s3`, `p4_M_std`, `p4_M_std_s2`, `p4_M_std_s3`, `p4_G_std`, `p4_MG` |

## Figure 3 — R6 (page 10)

Source: `paper/figures/make_figures.py` (fig_r6).

| guide | run keys |
|---|---|
| [`docs/reproduce/1_text.md`](reproduce/1_text.md) | `p4_4c_A_512`, `p4_4c_A_512_s2`, `p4_4c_A_512_s3`, `p4_4c_M_512`, `p4_4c_M_512_s2`, `p4_4c_M_512_s3`, `p4_4c_A_1536`, `p4_4c_A_1536_s2`, `p4_4c_A_1536_s3`, `p4_4c_M_1536`, `p4_4c_M_1536_s2`, `p4_4c_M_1536_s3`, `p4_A_std`, `p4_A_std_s2`, `p4_A_std_s3`, `p4_M_std`, `p4_M_std_s2`, `p4_M_std_s3` |

## Figure 4 — R4 (page 13)

Source: `paper/figures/make_figures.py` (fig_r4).

| guide | run keys |
|---|---|
| [`docs/reproduce/3_wikipedia.md`](reproduce/3_wikipedia.md) | `p4b_A_std`, `p4b_A_std_s2`, `p4b_A_std_s3`, `p4b_M_std_al`, `p4b_M_std_al_s2`, `p4b_M_std_al_s3`, `p4b_M_rec_wiki_oracle_sqrt`, `p4b_M_rec_wiki_oracle_sqrt_s2`, `p4b_M_rec_wiki_oracle_sqrt_s3` |

## Figure 5 — R5 (page 14)

Source: `paper/figures/make_figures.py` (fig_r5).

| guide | run keys |
|---|---|
| [`docs/reproduce/1_text.md`](reproduce/1_text.md) | `p4_5b_M0_sqrt_a008`, `p4_step0c_A0_lowE`, `p4_step0c_M0_lowE` |

## Figure 6 — R7 (page 14)

Source: `paper/figures/make_figures.py` (fig_r7).

| guide | run keys |
|---|---|
| [`docs/reproduce/1_text.md`](reproduce/1_text.md) | `p4_4c_A_512`, `p4_4c_A_512_s2`, `p4_4c_A_512_s3`, `p4_A_std`, `p4_A_std_s2`, `p4_A_std_s3`, `p4_4c_A_1536`, `p4_4c_A_1536_s2`, `p4_4c_A_1536_s3`, `p4_5a_A_2304`, `p4_5a_A_2304_s2`, `p4_5a_A_2304_s3`, `p4_4c_M_512`, `p4_4c_M_512_s2`, `p4_4c_M_512_s3`, `p4_M_std`, `p4_M_std_s2`, `p4_M_std_s3`, `p4_4c_M_1536`, `p4_4c_M_1536_s2`, `p4_4c_M_1536_s3`, `p4_5a_M_2304_int8`, `p4_5b_M_lr_sqrt_512`, `p4_5b_M_lr_sqrt_512_s2`, `p4_5b_M_lr_sqrt_512_s3`, `p4_5b_M_lr_sqrt_a008`, `p4_5b_M_lr_sqrt_a008_s2`, `p4_5b_M_lr_sqrt_a008_s3`, `p4_5b_M_lr_sqrt_1536`, `p4_5b_M_lr_sqrt_1536_s2`, `p4_5b_M_lr_sqrt_1536_s3`, `p4_5b_M_lr_sqrt_2304_int8`, `p4_5b_M_lr_sqrt_2304_int8_s2`, `p4_5b_M_lr_sqrt_2304_int8_s3` |

## Table 1 — R12 (page 9)

Source: `docs/paper/tables/R12.md` (trace).

| guide | run keys |
|---|---|
| [`docs/reproduce/2_bios.md`](reproduce/2_bios.md) | `p35_cal36_N80k_s1`, `p35_A_N80k_s2`, `p35_A_N80k_s3`, `p35_B_N80k_s1`, `p35_C_N80k_s1`, `p35_C_N80k_s2`, `p35_C_N80k_s3`, `s4_Isum_N80k_s1`, `s4_Isum_N80k_s2`, `s4_Isum_N80k_s3`, `s4_Iatt_N80k_s1`, `s4_Iattmax_N80k_s1` |

## Table 2 — R3 (page 10)

Source: `docs/paper/tables/R3.md` (trace).

| guide | run keys |
|---|---|
| [`docs/reproduce/1_text.md`](reproduce/1_text.md) | `p4_A_std`, `p4_A_std_s2`, `p4_A_std_s3`, `p4_M_std`, `p4_M_std_s2`, `p4_M_std_s3`, `p4_A_std_text750`, `p4_A_std_text`, `p4_G_std`, `p4_MG` |

## Table 3 — R6 (page 11)

Source: `docs/paper/tables/R6.md` (trace).

| guide | run keys |
|---|---|
| [`docs/reproduce/1_text.md`](reproduce/1_text.md) | `p4_4c_A_512`, `p4_4c_A_512_s2`, `p4_4c_A_512_s3`, `p4_4c_M_512`, `p4_4c_M_512_s2`, `p4_4c_M_512_s3`, `p4_A_std`, `p4_A_std_s2`, `p4_A_std_s3`, `p4_M_std`, `p4_M_std_s2`, `p4_M_std_s3`, `p4_4c_A_1536`, `p4_4c_A_1536_s2`, `p4_4c_A_1536_s3`, `p4_4c_M_1536`, `p4_4c_M_1536_s2`, `p4_4c_M_1536_s3`, `p4_4c_MoE_512`, `p4_4c_MoE_512_s2`, `p4_4c_MoE_512_s3`, `p4_4c_MoE_M_512`, `p4_4c_MoE_shared_512`, `p4_4c_MoE_M_shared_512`, `p4_4c_MoE_M_shared_512_s2`, `p4_4c_MoE_M_shared_512_s3` |

## Table 4 — R5 (page 12)

Source: `docs/paper/tables/R5_n3.md` (trace).

| guide | run keys |
|---|---|
| [`docs/reproduce/3_wikipedia.md`](reproduce/3_wikipedia.md) | `p4b_A_std`, `p4b_A_std_s2`, `p4b_A_std_s3`, `p4b_M_std_al`, `p4b_M_std_al_s2`, `p4b_M_std_al_s3`, `p4b_M_rec_wiki_oracle_sqrt`, `p4b_M_rec_wiki_oracle_sqrt_s2`, `p4b_M_rec_wiki_oracle_sqrt_s3` |

## Table 5 — R7_rowstep (page 15)

Source: `docs/paper/tables/R7_rowstep.md` (trace).

| guide | run keys |
|---|---|
| [`docs/reproduce/1_text.md`](reproduce/1_text.md) | `p4_5b_M_lr_sqrt_512`, `p4_5b_M_lr_sqrt_512_s2`, `p4_5b_M_lr_sqrt_512_s3`, `p4_4c_M_512`, `p4_4c_M_512_rerun`, `p4_4c_M_512_s2`, `p4_4c_M_512_s3`, `p4_4c_A_512`, `p4_4c_A_512_s2`, `p4_4c_A_512_s3`, `p4_5b_M_lr_sqrt_a008`, `p4_5b_M_lr_sqrt_a008_s2`, `p4_5b_M_lr_sqrt_a008_s3`, `p4_M_std`, `p4_M_std_s2`, `p4_M_std_s3`, `p4_A_std`, `p4_A_std_s2`, `p4_A_std_s3`, `p4_5b_M_lr_sqrt_1536`, `p4_5b_M_lr_sqrt_1536_s2`, `p4_5b_M_lr_sqrt_1536_s3`, `p4_4c_M_1536`, `p4_4c_M_1536_s2`, `p4_4c_M_1536_s3`, `p4_4c_A_1536`, `p4_4c_A_1536_s2`, `p4_4c_A_1536_s3`, `p4_5b_M_lr_sqrt_2304_int8`, `p4_5b_M_lr_sqrt_2304_int8_s2`, `p4_5b_M_lr_sqrt_2304_int8_s3`, `p4_5a_M_2304_int8`, `p4_5a_A_2304`, `p4_5a_A_2304_s2`, `p4_5a_A_2304_s3`, `p4_step0c_M0_lowE`, `p4_5b_M0_sqrt_a008` |

## Table 6 — R3_unloading (page 17)

Source: `docs/paper/tables/R3.md` (trace).

| guide | run keys |
|---|---|
| [`docs/reproduce/1_text.md`](reproduce/1_text.md) | `p4_A_std`, `p4_A_std_s2`, `p4_A_std_s3`, `p4_M_std`, `p4_M_std_s2`, `p4_M_std_s3`, `p4_A_std_text750`, `p4_A_std_text`, `p4_G_std`, `p4_MG` |

## Table 7 — R8 (page 18)

Source: `docs/paper/tables/R8.md` (trace).

| guide | run keys |
|---|---|
| [`docs/reproduce/1_text.md`](reproduce/1_text.md) | `cache_check` |

## Table 8 — A1_summary (page 22)

Source: Table A1 (`docs/paper/tables/A1_paper.md`).

No runs of its own: a summary of the pre-registration tables.

## Table 9 — cfg_arch (page 23)

Source: `docs/paper/tables/B5_config.md` (trace).

| guide | run keys |
|---|---|
| [`docs/reproduce/1_text.md`](reproduce/1_text.md) | `<run>` |

## Table 10 — cfg_train (page 24)

Source: `docs/paper/tables/B5_config.md` (trace).

| guide | run keys |
|---|---|
| [`docs/reproduce/1_text.md`](reproduce/1_text.md) | `<run>` |

## Table 11 — gradmask (page 25)

Source: `docs/paper/tables/R5.md` (trace).

| guide | run keys |
|---|---|
| [`docs/reproduce/3_wikipedia.md`](reproduce/3_wikipedia.md) | `p4b_A_std`, `p4b_M_std_al`, `p4b_M_std_al_wm` |

## Table 12 — B1 (page 25)

Source: `docs/paper/tables/B1.md` (trace).

| guide | run keys |
|---|---|
| [`docs/reproduce/1_text.md`](reproduce/1_text.md) | `p4_G_std`, `p4_M_std` |

## Table 13 — B2 (page 25)

Source: `docs/paper/tables/B2.md` (trace).

| guide | run keys |
|---|---|
| [`docs/reproduce/1_text.md`](reproduce/1_text.md) | `p4_step0b_M0`, `p4_step0b_M0_d64`, `p4_step0b_M0_rB`, `p4_step0b_M0_rB_d64` |

## Table 14 — B3 (page 26)

Source: `docs/paper/tables/B3.md` (trace).

| guide | run keys |
|---|---|
| [`docs/reproduce/1_text.md`](reproduce/1_text.md) | `p4_4c_M_512_W1`, `p4_4c_M_512_W4`, `p4_4c_M_512_W16`, `p4_4c_M_512_W64`, `p4_4c_M_512`, `p4_4c_M_512_s2`, `p4_4c_M_512_s3` |

## Table 15 — B4 (page 27)

Source: `docs/paper/tables/B4.md` (trace).

| guide | run keys |
|---|---|
| [`docs/reproduce/1_text.md`](reproduce/1_text.md) | `p4_M_std`, `p4_M_std_s2`, `p4_M_std_s3`, `p4_5b_M_lr_df`, `p4_5b_M_lr_bio`, `p4_5b_M_mask_oracle`, `p4_5b_M_adagrad_960_f16`, `p4_step0c_M0_lowE`, `p4_5b_M0_dump_lowE`, `p4_5b_M0_sqrt_a003`, `p4_5b_M0_sqrt_a005`, `p4_5b_M0_sqrt_a008`, `p4_5b_M0_sqrt_a012`, `p4_5b_M0_sqrt_a020`, `p4_5b_M0_adagrad_008` |

## Table 16 — C1 (page 28)

Source: `docs/paper/tables/C1.md` (trace).

| guide | run keys |
|---|---|
| [`docs/reproduce/2_bios.md`](reproduce/2_bios.md) | `p3c_A_s1`, `p3c_A_s2`, `p3c_A_s3`, `rv_R1_s4`, `rv_R2p_s1`, `rv_R2p_s2`, `rv_R2p_s3`, `rv_R3p_s1_lr1.5e-3`, `rv_R3p_s2_lr1.5e-3`, `rv_R3p_s3_lr1.5e-3` |

## Table 17 — C2 (page 28)

Source: `docs/paper/tables/C2.md` (trace).

| guide | run keys |
|---|---|
| [`docs/reproduce/1_text.md`](reproduce/1_text.md) | `p4_A`, `p4_M`, `p4_G` |

## Table 18 — E1 (page 29)

Source: `docs/paper/tables/E1.md` (trace).

| guide | run keys |
|---|---|
| [`docs/reproduce/1_text.md`](reproduce/1_text.md) | `p4_4c_A_1536`, `p4_4c_M_1536`, `p4_5a_A_2304`, `p4_5a_A_2304_s2`, `p4_5a_A_2304_s3`, `p4_5a_M_2304_int8`, `p4_5b_M_lr_sqrt_2304_int8`, `p4_5b_M_lr_sqrt_2304_int8_s2`, `p4_5b_M_lr_sqrt_2304_int8_s3` |

## Table 19 — full_R12 (page 29)

Source: `docs/paper/tables/R12.md` (trace).

| guide | run keys |
|---|---|
| [`docs/reproduce/2_bios.md`](reproduce/2_bios.md) | `p35_cal36_N80k_s1`, `p35_A_N80k_s2`, `p35_A_N80k_s3`, `p35_B_N80k_s1`, `p35_C_N80k_s1`, `p35_C_N80k_s2`, `p35_C_N80k_s3`, `s4_Isum_N80k_s1`, `s4_Isum_N80k_s2`, `s4_Isum_N80k_s3`, `s4_Iatt_N80k_s1`, `s4_Iattmax_N80k_s1` |

## Table 20 — full_R3 (page 30)

Source: `docs/paper/tables/R3.md` (trace).

| guide | run keys |
|---|---|
| [`docs/reproduce/1_text.md`](reproduce/1_text.md) | `p4_A_std`, `p4_A_std_s2`, `p4_A_std_s3`, `p4_M_std`, `p4_M_std_s2`, `p4_M_std_s3`, `p4_A_std_text750`, `p4_A_std_text`, `p4_G_std`, `p4_MG` |

## Table 21 — full_R6 (page 31)

Source: `docs/paper/tables/R6.md` (trace).

| guide | run keys |
|---|---|
| [`docs/reproduce/1_text.md`](reproduce/1_text.md) | `p4_4c_A_512`, `p4_4c_A_512_s2`, `p4_4c_A_512_s3`, `p4_4c_M_512`, `p4_4c_M_512_s2`, `p4_4c_M_512_s3`, `p4_A_std`, `p4_A_std_s2`, `p4_A_std_s3`, `p4_M_std`, `p4_M_std_s2`, `p4_M_std_s3`, `p4_4c_A_1536`, `p4_4c_A_1536_s2`, `p4_4c_A_1536_s3`, `p4_4c_M_1536`, `p4_4c_M_1536_s2`, `p4_4c_M_1536_s3`, `p4_4c_MoE_512`, `p4_4c_MoE_512_s2`, `p4_4c_MoE_512_s3`, `p4_4c_MoE_M_512`, `p4_4c_MoE_shared_512`, `p4_4c_MoE_M_shared_512`, `p4_4c_MoE_M_shared_512_s2`, `p4_4c_MoE_M_shared_512_s3` |

## Table 22 — full_R5 (page 32)

Source: `docs/paper/tables/R5_n3.md` (trace).

| guide | run keys |
|---|---|
| [`docs/reproduce/3_wikipedia.md`](reproduce/3_wikipedia.md) | `p4b_A_std`, `p4b_A_std_s2`, `p4b_A_std_s3`, `p4b_M_std_al`, `p4b_M_std_al_s2`, `p4b_M_std_al_s3`, `p4b_M_rec_wiki_oracle_sqrt`, `p4b_M_rec_wiki_oracle_sqrt_s2`, `p4b_M_rec_wiki_oracle_sqrt_s3` |

## Table 23 — full_R7_rowstep (page 33)

Source: `docs/paper/tables/R7_rowstep.md` (trace).

| guide | run keys |
|---|---|
| [`docs/reproduce/1_text.md`](reproduce/1_text.md) | `p4_5b_M_lr_sqrt_512`, `p4_5b_M_lr_sqrt_512_s2`, `p4_5b_M_lr_sqrt_512_s3`, `p4_4c_M_512`, `p4_4c_M_512_rerun`, `p4_4c_M_512_s2`, `p4_4c_M_512_s3`, `p4_4c_A_512`, `p4_4c_A_512_s2`, `p4_4c_A_512_s3`, `p4_5b_M_lr_sqrt_a008`, `p4_5b_M_lr_sqrt_a008_s2`, `p4_5b_M_lr_sqrt_a008_s3`, `p4_M_std`, `p4_M_std_s2`, `p4_M_std_s3`, `p4_A_std`, `p4_A_std_s2`, `p4_A_std_s3`, `p4_5b_M_lr_sqrt_1536`, `p4_5b_M_lr_sqrt_1536_s2`, `p4_5b_M_lr_sqrt_1536_s3`, `p4_4c_M_1536`, `p4_4c_M_1536_s2`, `p4_4c_M_1536_s3`, `p4_4c_A_1536`, `p4_4c_A_1536_s2`, `p4_4c_A_1536_s3`, `p4_5b_M_lr_sqrt_2304_int8`, `p4_5b_M_lr_sqrt_2304_int8_s2`, `p4_5b_M_lr_sqrt_2304_int8_s3`, `p4_5a_M_2304_int8`, `p4_5a_A_2304`, `p4_5a_A_2304_s2`, `p4_5a_A_2304_s3`, `p4_step0c_M0_lowE`, `p4_5b_M0_sqrt_a008` |

## Table 24 — full_R8 (page 34)

Source: `docs/paper/tables/R8.md` (trace).

| guide | run keys |
|---|---|
| [`docs/reproduce/1_text.md`](reproduce/1_text.md) | `cache_check` |
