## Contributing

- `main` is protected: changes land only through pull requests reviewed by the owner (Alexey A. Belyakov, @Truely802; `.github/CODEOWNERS`).
- The bioS generator (`data/bios/`, `data/phase4/stand.py`), the κ evaluator (`analysis/p3_gate.py`, `eval/compose.py`, `eval/kappa_real.py`,
  `data/phase4/evaluate.py`) and `results/` are not changed by any pull request. This is a rule of the project: the numbers of the paper are
  computed by these files or stored there.
- New runs are added only as a numbered release item, each with `results/<run key>/source.json` (the run directory, the commit, the dates and
  the sha256 of the log). Directories of `results/` added before this rule carry no `source.json` (their provenance is given in the sections
  above): `p35_A_N80k_s2`, `p35_A_N80k_s3`, `p35_B_N80k_s1`, `p35_C_N80k_s1`, `p35_C_N80k_s2`, `p35_C_N80k_s3`, `p35_Cp_N80k_s1`, `p35_Cp_N80k_s2`, `p35_Cp_N80k_s3`, `p35_cal36_N40k_s1`, `p35_cal36_N80k_s1`, `p35_cal_N20k_s1`, `p35_cal_N40k_s1`, `p4_4c_A_1536`, `p4_4c_A_512`, `p4_4c_M_512`, `p4_A_std`, `p4_A_std_s2`, `p4_A_std_s3`, `p4_A_std_text`, `p4_A_std_text750`, `p4_M_std_s2`, `p4_M_std_s3`, `p4b_A_std`, `p4b_M_std_al`, `p4b_M_std_al_wm`, `p4b_build`, `repro_check`, `rv_R3p_s1_lr1.5e-3`, `rv_R3p_s2_lr1.5e-3`, `rv_R3p_s3_lr1.5e-3`, `s4_Iatt_N80k_s1`, `s4_Iattmax_N80k_s1`, `s4_Isum_N80k_s1`, `s4_Isum_N80k_s2`, `s4_Isum_N80k_s3`, `s5a_acc_Isum_N80k_s1`, `s5b_acc_Isum_N80k_s1`, `s6_RU0_N80k_s1`, `s6_RU25_N80k_s1`, `s6_RU25_N80k_s2`, `s6_RU25_N80k_s3`, `s6_RU5_N80k_s1`, `stands`.
