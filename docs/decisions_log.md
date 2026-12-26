# Decisions log: cleaning (03_cleaning.ipynb)

Generated 2026-12-26 by `03_cleaning.ipynb`. Raw file `EGX_FD_EDA_dataset.csv` (MD5 `fd4b3690d91a93f1f9d89ce86dc6bb9f`) was not modified.

## Switch settings (supervisor-approved decisions)

- `P1_INTEREST_RULE` = **True**
- `P2_EXCLUDE_FIRMS` = **True**
- `P3_MACRO_MINIMAL` = **True**
- `P4_DROP_DE` = **True**

## Steps

| Step | Rule | Counts affected |
|---|---|---|
| A1 month_end_f | Blank month_end filled from the same firm's nearest later year, then nearest earlier year. | 146 blanks filled, 0 left; HELI 2020 = 6 (June); 236 non-December rows. |
| A2 blank debt | debt and int_exp both blank -> debt = 0, flag debt_set_zero; only debt blank -> left blank (debt/TA median-filled inside each window). | 119 rows set to 0; 31 rows left blank. |
| A3 odd-length periods | Months between consecutive period_end dates; flows (revenue, EBIT, EBITDA, int_exp, pretax) x 12/months where not 12; flag period_adjusted. | HELI 2022 (18 months, x 0.667, train) and CFGH 2024 (11 months, x 1.091, test_2025). FD_t unchanged (EBIT and interest scaled by the same factor). |
| A4 EGP/USD 2020 | EGPUSD 2020 = World Bank PA.NUS.FCRF 2020 annual average (15.7592). Source: https://api.worldbank.org/v2/country/EGY/indicator/PA.NUS.FCRF?date=2020:2025&format=json  (live) | 147 rows (all of 2020) filled; MVETL recomputed for the 2020 USD rows in A5. |
| A4 GDP 2024 | RealGDP_growth 2024 replaced with World Bank NY.GDP.MKTP.KD.ZG (2.399). Source: https://api.worldbank.org/v2/country/EGY/indicator/NY.GDP.MKTP.KD.ZG?date=2020:2025&format=json  (live) | Dataset value 2.4; not a feature while P3_MACRO_MINIMAL = True. |
| A5 recompute ratios | All ratios rebuilt from raw items (formulas in notebook A5); Z2 uncapped, yardstick only. | 12 cells differ from the CSV, all explained by A3/A4 (0 unexpected). neg_equity = 1 in 36 rows. |
| B1 main label | FD_t = 1 if int_exp > 0 and EBIT < int_exp (blank interest = none). P1: EPPK 2022, EPPK 2024, RTVC 2022, PRCL 2021 set to 1 (interest blank but reported in adjacent years with comparable debt, pretax < EBIT), flag interest_rule_applied. | FD_t = 1 in 170 rows before P1, 174 after. |
| B2 FD_next / new_distress / split | FD_next = FD_t of the same firm in year t+1 (blank if no such row); new_distress = FD_next where FD_t = 0; split rebuilt from year. | Positives per split (CSV -> rebuilt): train 78->80, test_2024 23->24, test_2025 23->23; new distress: train 23->22, test_2024 11->11, test_2025 11->11. |
| B3 robustness labels | FD_robust_debtloss = FD_t OR (debt > 1, EBIT < 0, int_exp blank); FD_ebitda = int_exp > 0 and EBITDA < int_exp; FD_bench = (EBITDA < interest in t and t-1 AND mcap fell in t and t-1) OR (EBIT < 0 in t and t-1), blank interest = 0, three-valued logic; each with a *_next version. | Positives per split (train / test_2024 / test_2025): FD_next 80/24/23; FD_robust_debtloss_next 99/27/28; FD_ebitda_next 63/18/18; FD_bench_next 88/23/24 (blank 3/0/0). |
| C1 exclude firms | P2: drop ELSH, IDRE, ACAP, BONY (no CA/CL/TL). | 19 rows dropped; positives lost: train 0, test_2024 0, test_2025 0. |
| C2 exits | Rows with blank FD_next kept in clean_base with in_model_sample = 0, not modelled; pre-2025 ones listed in exits_to_check.csv. | 172 rows not modelled (16 pre-2025 exits in 15 firms). |
| C3 sector map | sector_map.csv created/merged; sector merged into the data where filled. | 166 firms listed; 949 rows have a sector. |
| D1 feature sets | HUY_SET = ['WCTA', 'RETA', 'EBITTA', '(TA-TL)/TL', 'lnMcap', 'debt/TA', 'neg_equity']; BENCH_SET = ['WCTA', 'RETA', 'EBITTA', 'MVETL', 'SalesTA', 'lnMcap']; MACRO = ['COVID', 'CPI_infl']. | Z2 kept uncapped as yardstick, not a feature. |

## Fitted inside each window (training rows only, `prep.prepare_window`)

- (a) `was_missing` flag for each feature with any blank in train or test; a flag identical in the training rows to an earlier one is dropped (first kept): W1: {'MVETL_was_missing': 'lnMcap_was_missing'}; W2: {'MVETL_was_missing': 'lnMcap_was_missing'};
- (b) blanks filled with the training median (including `debt/TA` where only debt is blank);
- (c) continuous features capped at the 1st/99th percentiles of the observed training values (not `COVID`, not 0/1 flags, not macro variables, which are the same for every firm in a year); Z2 never capped;
- (d) log1p on MVETL and SalesTA after capping;
- (e) StandardScaler fitted on training rows and stored (applied only for LR/SVM/MLP);
- (f) class weight = negatives / positives in training.

| Window | Train years | Train rows | Train positives | Train new distress | Test year | Test rows | Test positives | Test new distress | Class weight |
|---|---|---|---|---|---|---|---|---|---|
| W1 | 2020-2022 | 459 | 80 | 22 | 2023 | 162 | 24 | 11 | 4.7375 |
| W2 | 2020-2023 | 621 | 104 | 33 | 2024 | 156 | 23 | 11 | 4.9712 |

## Data facts recorded

- 6 USD-reporting firms (CFGH, EGSA, GPPL, MOIL, NDRL, SPHT), not 7.
- 146 blank `month_end` values (133 in 2020) filled into `month_end_f` from the same firm's nearest year; 236 non-December rows in the raw 968.
- CFGH switched from January to December year-ends (FY2024 = 11 months); HELI switched from June to December (FY2022 = 18 months).
- `year` is the financial year: January–March year-ends are counted in the previous year (e.g. CFGH's year ending Jan 2022 = 2021).
- PRCL's year ends in June: FY2021 = July 2020 to June 2021.
- ICFC and MBEG have no market value in any year (check whether they were listed during the window).
- GSSC has no retained earnings in any year, so RETA and Z2 are always missing for it.
- Revenue is blank in some years only (possible real gaps) for CCRS, COPR, CRST, EPCO, GMCI, ISMA, MMAT, NEDA, NHPS, ROTO.
- ALCN and ODIN transition rows were excluded earlier (non-12-month periods).
- Kept after the EGX sector check: EFIH, FWRY, OIH, ACAP, ICID, GMCI. Excluded as non-bank financial services: VLMR, RAYA, CCAP, AMIA, ODIN, AIHC, AFDI, KWIN.
- The benchmark label (`FD_bench`) treats blank interest as 0, the same as the main label (`FD_t`).
- EGPUSD for 2021–2025 in the dataset are year-end rates; the 2020 fill is the World Bank annual average (15.7592). The 2020 rate was stable, so the difference from a year-end figure is negligible (see A4).
- The dataset's GDP figures differ from the World Bank because Egypt reports GDP by fiscal year (July–June); GDP is not a model input.
- Macro values are matched by the `year` label (decision 8); test-year inflation, policy rate and EGP/USD lie above the training range.

## Stage A: replication of Huy [22] (04_stageA_huy.ipynb)

Run 2026-12-26. Switches: `P1_INTEREST_RULE` = True, `P2_EXCLUDE_FIRMS` = True, `P3_MACRO_MINIMAL` = True, `P4_DROP_DE` = True.

- **Target:** `FD_next` (distress in year t+1). **Features:** ['WCTA', 'RETA', 'EBITTA', '(TA-TL)/TL', 'lnMcap', 'debt/TA', 'neg_equity', 'CPI_infl'] plus their `was_missing` flags from `prepare_window()`. COVID left for Stage B.
- **Preparation:** `prep.prepare_window()` per window, fitted on training rows only (medians, 1st/99th caps, log1p, scaler, class weight). Trees use unscaled features; LR, SVM and MLP use scaled ones.
- **Models (Huy Appendix Table A1):** LR (L2, class weight = neg/pos, max_iter 1000); CART (depth 5, min leaf 20, balanced); RF (500 trees, depth 5, sqrt features, balanced); XGBoost (depth 3, 100 rounds, lr 0.1, subsample 0.8, colsample 0.8, scale_pos_weight = neg/pos); SVM (RBF, Platt probabilities, balanced, C and gamma tuned); MLP (100-100, ReLU, Adam, early stopping, alpha 0.001). random_state = 42.
- **Validation design:** the last training year of each window is held out (W1: inner-train 2020–2021, validation 2022; W2: inner-train 2020–2022, validation 2023), with `prepare_window()` refitted on the inner-train rows. SVM C/gamma chosen by validation PR-AUC; each model's cut-off = the probability maximising F1 on the validation year. Models are then refitted on the full window training rows and scored on the test year with that cut-off.
- **SVM choice:** W1: C = 0.1, gamma = scale; W2: C = 10.0, gamma = 0.01.

| Window | Model | Cut-off | Test ROC-AUC | Test PR-AUC | Distress rate | Recall | Precision | F1 | New distress caught |
|---|---|---|---|---|---|---|---|---|---|
| W1 | LR | 0.4024 | 0.838 | 0.465 | 0.148 | 0.292 | 0.538 | 0.378 | 1/11 |
| W1 | CART | 0.7633 | 0.763 | 0.403 | 0.148 | 0.458 | 0.550 | 0.500 | 1/11 |
| W1 | RF | 0.3620 | 0.827 | 0.528 | 0.148 | 0.708 | 0.486 | 0.576 | 5/11 |
| W1 | XGB | 0.2860 | 0.760 | 0.498 | 0.148 | 0.583 | 0.467 | 0.518 | 3/11 |
| W1 | SVM | 0.2663 | 0.657 | 0.275 | 0.148 | 0.042 | 0.333 | 0.074 | 0/11 |
| W1 | MLP | 0.0006 | 0.520 | 0.177 | 0.148 | 1.000 | 0.148 | 0.258 | 11/11 |
| W2 | LR | 0.1450 | 0.746 | 0.391 | 0.147 | 0.913 | 0.212 | 0.344 | 9/11 |
| W2 | CART | 0.7149 | 0.749 | 0.341 | 0.147 | 0.261 | 0.353 | 0.300 | 1/11 |
| W2 | RF | 0.4333 | 0.789 | 0.457 | 0.147 | 0.565 | 0.464 | 0.510 | 2/11 |
| W2 | XGB | 0.3660 | 0.804 | 0.484 | 0.147 | 0.565 | 0.464 | 0.510 | 3/11 |
| W2 | SVM | 0.0110 | 0.774 | 0.381 | 0.147 | 0.957 | 0.172 | 0.291 | 10/11 |
| W2 | MLP | 0.2688 | 0.740 | 0.326 | 0.147 | 0.130 | 0.273 | 0.176 | 0/11 |

**Deviations from Huy [22]:**
- MLP: scikit-learn has no dropout, so an L2 penalty (alpha = 0.001) is used instead; the MLP also has no class weights (the F1 cut-off handles imbalance).
- Tuning: one time-ordered validation year instead of Huy's k-fold cross-validation (fewer folds), because the forecast must look forward in time and only 3–4 training years exist.
- Target: next-year distress (`FD_next`); Huy appears to predict distress in the same year.
- Missing Huy variables: equity volatility and closing price are not in the dataset.
- Distress label excludes firms with no interest expense (see B1); the literal Huy label is a Stage B robustness check.

**Open issue (CPI with SVM / MLP):** CPI takes only 2–4 distinct values in training. After scaling, the validation-year CPI lies far outside the training range (W1: 2022 CPI is about 103 SD above the inner-train mean), so the RBF-SVM and the MLP give almost constant probabilities on the validation year (W1 SVM validation ROC-AUC 0.50 for every C/gamma). A check outside the notebook without CPI gave validation ROC-AUC 0.79 (SVM) and 0.80 (MLP) in W1. Their Stage A cut-offs and test results are therefore unreliable. Trees are unaffected; LR only slightly. To be decided with the supervisor before Stage B.

**Outputs:** `results/stageA_metrics.csv`, `results/stageA_predictions.csv`, supporting tables in `results/`, plots in `results/figures/`.

## Stage B: own additions (05_stageB.ipynb)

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

## Stage C: early-decline and recovery signals (06_stageC.ipynb)

Run 2026-12-26. Switches: `P1_INTEREST_RULE` = True, `P2_EXCLUDE_FIRMS` = True, `P3_MACRO_MINIMAL` = True, `P4_DROP_DE` = True.
Dynamic sample, same windows, `prepare_window()` per window and the same LR/RF/XGB settings as Stage B. Reference = block E, one model.
- C1. #1 distance to distress: cov_margin, icr_c (EBIT/interest, limited to [-5, 10]; 10 if no interest), int_burden, implied_rate, d_cov_margin. Blank for the 4 evidence-rule firm-years.
- C2. #6 sector-relative: EBITTA, RETA, WCTA, debt/TA, cov_margin minus the sector-year median (year median if the sector-year has < 3 firms).
- C3. #4 market (yearly only): BM, mkt_rel_ret, drop30 from year-end market value. Free daily prices cover only 6 months, so volatility is not built.
- C4. #2 split mode: the same model type fitted separately on FD_t = 0 (onset) and FD_t = 1 (recovery); one cut-off on the combined validation predictions.
- C5. #3 cash flow: loader ready (data/cashflow.csv); annual statements free for FY2021-FY2025 only. #5 quarterly statements: not used.
- C6. Choice on the validation year only: highest validation PR-AUC, kept only if it beats the reference by >= 0.02.
- C7. Random Forest choice: W1 (predicting 2024): E+DIST / split; W2 (predicting 2025): E+DIST / single.
- C8. #7 label check: results/stageC_label_check.csv (to be filled from annual reports).
- C9. Dashboard model (rule set before scoring the test years): the W2 validation choice for the Random Forest.
- C10. Fixed watchlist: errors also compared on the top 15% of test firm-years by probability (results/stageC_watchlist.csv).

