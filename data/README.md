# Data

The company figures were collected in October 2026 from the standardised financial statements on StockAnalysis (data by S&P Global Market Intelligence). These figures are licensed by the provider, and all rights remain with it. The files are included for academic examination only. **Please do not copy, share or reuse them.** They may be removed after the examination.

## Files

| File | Content |
|---|---|
| `raw/EGX_FD_EDA_dataset.csv` | 968 firm-years of 170 firms, fiscal years 2020 to 2025. MD5: `fd4b3690d91a93f1f9d89ce86dc6bb9f` |
| `raw/real_2026_test_to_fill.xlsx` | FY2026 results of firms with June and August year-ends |
| `sector_map.csv` | Sector of each firm |
| `exits_to_check.csv` | Firms without a following year |
| `updates/TEMPLATE_quarterly.csv` | Template for newly published results |
| `clean_base.csv` | Cleaned dataset with labels and predictors |
| `W1_train.csv`, `W1_test.csv` | Prepared tables of window W1 |
| `W2_train.csv`, `W2_test.csv` | Prepared tables of window W2 |
| `window_fitted_values.json` | Medians, caps and scaling values learned from the training rows |

The raw files are never modified. Notebook 03 creates `clean_base.csv`, the tables of both windows and `window_fitted_values.json`.

Macroeconomic data: inflation, GDP growth and the exchange rate can be updated from the World Bank API with `python src/refresh.py macro`.

All columns are explained in [`docs/feature_dictionary.csv`](../docs/feature_dictionary.csv).
