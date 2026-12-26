# Stage B: own additions (05_stageB.ipynb)

Run 2026-12-26. Switches: `P1_INTEREST_RULE` = True, `P2_EXCLUDE_FIRMS` = True, `P3_MACRO_MINIMAL` = True, `P4_DROP_DE` = True.
Same windows, `prepare_window()` per window (training rows only) and validation design as Stage A. Windows are labelled by the year predicted: W1 (predicting 2024) = train 2020–2022, test 2023 rows; W2 (predicting 2025) = train 2020–2023, test 2024 rows. random_state = 42. `prep.py` unchanged.

- **Yardsticks (no training):** persistence (score = prediction = this year's status `FD_t`, or the current-year version of a backup label); Altman Z″ (score = −Z2, uncapped; secondary prediction Z2 < 1.1, Altman's distress zone). The main comparison scores models and yardsticks on the same test rows (rows with Z2: one row per test year lacks Z2).
- **Core models:** LR, RF, XGBoost (Stage A settings) and LightGBM (max_depth 3, num_leaves 7, 100 rounds, learning rate 0.1, subsample 0.8 with bagging every round, colsample 0.8, min_child_samples 20, scale_pos_weight = class weight). LightGBM was not tuned further: with one validation year per window, more tuning would amount to model selection leaning on the test years.
- **Feature blocks (full window samples):** A accounting (WCTA, RETA, EBITTA, (TA−TL)/TL, debt/TA, neg_equity); B = A + lnMcap, MVETL; C = B + COVID, CPI_infl; also HUY_SET + macro and BENCH_SET + macro.
- **Dynamic clues, like-for-like sample:** change from the same firm's previous consecutive year (d_EBITTA, d_RETA, d_WCTA, d_debtTA, d_lnMcap; sales_growth blank if prior revenue ≤ 0 or missing) and `FD_t` as a 0/1 clue. Only firm-years with a previous consecutive year (2021 onwards) are used in training, validation and test, so blocks C (reference), D (C + change clues) and E (D + FD_t) are compared on identical rows. W1: inner-train 2021, validation 2022, test 2023; W2: inner-train 2021–2022, validation 2023, test 2024. Remaining blanks in the clues are median-filled with was_missing flags by `prepare_window()`.
- **New-distress test:** test rows with Z2 and FD_t = 0. Persistence assigns the same score to all of these rows by construction (ROC-AUC 0.5, PR-AUC = new-distress rate).
- **Robustness labels:** block C (full samples) re-run with FD_robust_debtloss_next, FD_ebitda_next and FD_bench_next; rows with a blank label are dropped; FD_t not used.
- **Bootstrap:** 1000 resamples of the test rows, stratified by the label, shared by all scorers (paired). 95% percentile intervals for ROC-AUC and PR-AUC; paired differences best model − persistence and best model − Z″, where the best model is chosen on **validation** PR-AUC (block C full sample, block E dynamic sample).

**Main comparison (main label, test rows with Z2), ROC-AUC and PR-AUC with 95% intervals:**

| Window | Sample | Scorer | ROC-AUC | PR-AUC | Distress rate |
|---|---|---|---|---|---|
| W1 (predicting 2024) | dynamic | LGBM (E) | 0.756 [0.625, 0.871] | 0.428 [0.304, 0.626] | 0.150 |
| W1 (predicting 2024) | dynamic | LR (E) | 0.830 [0.748, 0.903] | 0.525 [0.379, 0.720] | 0.150 |
| W1 (predicting 2024) | dynamic | RF (E) | 0.846 [0.758, 0.917] | 0.551 [0.399, 0.725] | 0.150 |
| W1 (predicting 2024) | dynamic | XGB (E) | 0.797 [0.686, 0.898] | 0.460 [0.329, 0.678] | 0.150 |
| W1 (predicting 2024) | dynamic | Altman Z'' (yardstick) | 0.694 [0.578, 0.797] | 0.304 [0.204, 0.467] | 0.150 |
| W1 (predicting 2024) | dynamic | Persistence (yardstick) | 0.745 [0.643, 0.836] | 0.421 [0.278, 0.591] | 0.150 |
| W1 (predicting 2024) | full | LGBM (C) | 0.772 [0.649, 0.882] | 0.472 [0.327, 0.722] | 0.149 |
| W1 (predicting 2024) | full | LR (C) | 0.847 [0.774, 0.909] | 0.465 [0.339, 0.675] | 0.149 |
| W1 (predicting 2024) | full | RF (C) | 0.833 [0.748, 0.914] | 0.554 [0.399, 0.738] | 0.149 |
| W1 (predicting 2024) | full | XGB (C) | 0.787 [0.666, 0.898] | 0.511 [0.360, 0.739] | 0.149 |
| W1 (predicting 2024) | full | Altman Z'' (yardstick) | 0.691 [0.579, 0.802] | 0.302 [0.208, 0.473] | 0.149 |
| W1 (predicting 2024) | full | Persistence (yardstick) | 0.745 [0.645, 0.849] | 0.420 [0.271, 0.617] | 0.149 |
| W2 (predicting 2025) | dynamic | LGBM (E) | 0.805 [0.690, 0.908] | 0.591 [0.418, 0.782] | 0.149 |
| W2 (predicting 2025) | dynamic | LR (E) | 0.799 [0.670, 0.903] | 0.556 [0.399, 0.752] | 0.149 |
| W2 (predicting 2025) | dynamic | RF (E) | 0.793 [0.681, 0.892] | 0.473 [0.337, 0.707] | 0.149 |
| W2 (predicting 2025) | dynamic | XGB (E) | 0.827 [0.719, 0.928] | 0.663 [0.501, 0.836] | 0.149 |
| W2 (predicting 2025) | dynamic | Altman Z'' (yardstick) | 0.640 [0.515, 0.755] | 0.327 [0.191, 0.498] | 0.149 |
| W2 (predicting 2025) | dynamic | Persistence (yardstick) | 0.723 [0.628, 0.828] | 0.356 [0.236, 0.529] | 0.149 |
| W2 (predicting 2025) | full | LGBM (C) | 0.795 [0.670, 0.897] | 0.534 [0.375, 0.715] | 0.148 |
| W2 (predicting 2025) | full | LR (C) | 0.743 [0.621, 0.846] | 0.386 [0.247, 0.574] | 0.148 |
| W2 (predicting 2025) | full | RF (C) | 0.781 [0.662, 0.883] | 0.477 [0.320, 0.666] | 0.148 |
| W2 (predicting 2025) | full | XGB (C) | 0.770 [0.647, 0.872] | 0.447 [0.290, 0.649] | 0.148 |
| W2 (predicting 2025) | full | Altman Z'' (yardstick) | 0.642 [0.520, 0.758] | 0.327 [0.195, 0.502] | 0.148 |
| W2 (predicting 2025) | full | Persistence (yardstick) | 0.723 [0.618, 0.825] | 0.356 [0.229, 0.531] | 0.148 |

**Paired differences (best model − yardstick):**

| Window | Sample | Subset | Model | vs | Metric | Difference [95% CI] | Share model higher |
|---|---|---|---|---|---|---|---|
| W1 (predicting 2024) | full | z2_rows | LGBM (C) | Persistence | ROC_AUC | +0.027 [-0.090, +0.142] | 0.67 |
| W1 (predicting 2024) | full | z2_rows | LGBM (C) | Persistence | PR_AUC | +0.052 [-0.084, +0.242] | 0.82 |
| W1 (predicting 2024) | full | z2_rows | LGBM (C) | Altman Z'' | ROC_AUC | +0.081 [-0.079, +0.231] | 0.84 |
| W1 (predicting 2024) | full | z2_rows | LGBM (C) | Altman Z'' | PR_AUC | +0.171 [-0.026, +0.411] | 0.95 |
| W1 (predicting 2024) | full | new_distress | LGBM (C) | Persistence | ROC_AUC | +0.145 [-0.038, +0.313] | 0.94 |
| W1 (predicting 2024) | full | new_distress | LGBM (C) | Persistence | PR_AUC | +0.157 [+0.020, +0.403] | 1.00 |
| W1 (predicting 2024) | full | new_distress | LGBM (C) | Altman Z'' | ROC_AUC | +0.059 [-0.210, +0.333] | 0.68 |
| W1 (predicting 2024) | full | new_distress | LGBM (C) | Altman Z'' | PR_AUC | +0.125 [-0.087, +0.368] | 0.84 |
| W1 (predicting 2024) | dynamic | z2_rows | RF (E) | Persistence | ROC_AUC | +0.101 [+0.022, +0.188] | 0.99 |
| W1 (predicting 2024) | dynamic | z2_rows | RF (E) | Persistence | PR_AUC | +0.130 [-0.003, +0.265] | 0.97 |
| W1 (predicting 2024) | dynamic | z2_rows | RF (E) | Altman Z'' | ROC_AUC | +0.152 [+0.038, +0.269] | 1.00 |
| W1 (predicting 2024) | dynamic | z2_rows | RF (E) | Altman Z'' | PR_AUC | +0.247 [+0.099, +0.393] | 1.00 |
| W1 (predicting 2024) | dynamic | new_distress | RF (E) | Persistence | ROC_AUC | +0.259 [+0.112, +0.380] | 1.00 |
| W1 (predicting 2024) | dynamic | new_distress | RF (E) | Persistence | PR_AUC | +0.142 [+0.051, +0.394] | 1.00 |
| W1 (predicting 2024) | dynamic | new_distress | RF (E) | Altman Z'' | ROC_AUC | +0.171 [-0.054, +0.386] | 0.94 |
| W1 (predicting 2024) | dynamic | new_distress | RF (E) | Altman Z'' | PR_AUC | +0.109 [-0.032, +0.338] | 0.93 |
| W2 (predicting 2025) | full | z2_rows | RF (C) | Persistence | ROC_AUC | +0.058 [-0.034, +0.145] | 0.89 |
| W2 (predicting 2025) | full | z2_rows | RF (C) | Persistence | PR_AUC | +0.122 [-0.008, +0.263] | 0.97 |
| W2 (predicting 2025) | full | z2_rows | RF (C) | Altman Z'' | ROC_AUC | +0.139 [+0.045, +0.239] | 1.00 |
| W2 (predicting 2025) | full | z2_rows | RF (C) | Altman Z'' | PR_AUC | +0.151 [+0.002, +0.323] | 0.98 |
| W2 (predicting 2025) | full | new_distress | RF (C) | Persistence | ROC_AUC | +0.131 [-0.040, +0.288] | 0.94 |
| W2 (predicting 2025) | full | new_distress | RF (C) | Persistence | PR_AUC | +0.071 [+0.013, +0.290] | 0.99 |
| W2 (predicting 2025) | full | new_distress | RF (C) | Altman Z'' | ROC_AUC | +0.135 [-0.011, +0.299] | 0.96 |
| W2 (predicting 2025) | full | new_distress | RF (C) | Altman Z'' | PR_AUC | +0.070 [+0.004, +0.260] | 0.98 |
| W2 (predicting 2025) | dynamic | z2_rows | RF (E) | Persistence | ROC_AUC | +0.070 [-0.010, +0.150] | 0.96 |
| W2 (predicting 2025) | dynamic | z2_rows | RF (E) | Persistence | PR_AUC | +0.117 [+0.029, +0.277] | 0.99 |
| W2 (predicting 2025) | dynamic | z2_rows | RF (E) | Altman Z'' | ROC_AUC | +0.153 [+0.071, +0.251] | 1.00 |
| W2 (predicting 2025) | dynamic | z2_rows | RF (E) | Altman Z'' | PR_AUC | +0.146 [+0.001, +0.355] | 0.97 |
| W2 (predicting 2025) | dynamic | new_distress | RF (E) | Persistence | ROC_AUC | +0.144 [-0.015, +0.306] | 0.96 |
| W2 (predicting 2025) | dynamic | new_distress | RF (E) | Persistence | PR_AUC | +0.096 [+0.014, +0.346] | 1.00 |
| W2 (predicting 2025) | dynamic | new_distress | RF (E) | Altman Z'' | ROC_AUC | +0.150 [-0.009, +0.306] | 0.97 |
| W2 (predicting 2025) | dynamic | new_distress | RF (E) | Altman Z'' | PR_AUC | +0.095 [+0.002, +0.317] | 0.98 |

**SHAP stability (block E, W1 vs W2):** RF: Spearman 0.96, top-5 overlap 4/5; XGB: Spearman 0.92, top-5 overlap 3/5; LGBM: Spearman 0.89, top-5 overlap 4/5.

**Outputs:** `results/stageB_metrics.csv`, `stageB_bootstrap.csv`, `stageB_shap_stability.csv`, `stageB_predictions.csv`, `stageB_features.csv`, `stageB_fit_info.csv`; figures `results/figures/stageB_*`.

**Run order:** re-running 03 erases this section (and Stage A); re-run 04 and then 05.
