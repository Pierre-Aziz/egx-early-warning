# Stage C: early-decline and recovery signals (06_stageC.ipynb)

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
