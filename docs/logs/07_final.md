# Final model (07_final_model.ipynb)

Run 2026-12-26.
- F1. Final model: Random Forest, block E + distance to distress, one model (Stage C rule C9). Trained on FY2021-FY2024 rows for the 2026 list.
- F2. Rolling out-of-sample predictions for 2022-2024 rows; 2023 and 2024 match Stage C exactly.
- F3. Platt calibration fitted on earlier years only (W1: 2022; W2: 2022-2023; final: 2022-2024).
- F4. Tiers: red if calibrated probability >= 0.5; amber if >= the watch line (highest cut-off flagging >= 80% of distressed firms in the calibration years; final 0.115); green below.
- F5. Pooled test years (2024 + 2025 outcomes), firm-level bootstrap with 2,000 resamples.
  Pooled PR-AUC: final 0.570, reference 0.493, persistence 0.387, Z'' 0.314.
- F6. The benchmark's two-year label is excluded from all comparisons (not comparable: it contains the current year's distress).
- F7. 2026 list: 156 firms scored; 0 without an FY2024 row not scored.
- F8. The newest year is detected automatically: adding FY2026 statements to the raw data and running run_all.py re-scores the 2027 list with the same model, calibration and tiers.
