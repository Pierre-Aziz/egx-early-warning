# Stage A: replication of Huy [22] (04_stageA_huy.ipynb)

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
