# EGX early-warning model for financial distress

Code and results of the bachelor thesis **"Predicting Financial Distress in EGX Listed Firms: An Explainable Early Warning Tool"** (Pierre Ashraf Alfy, German International University).

The project predicts whether a non-financial firm listed on the Egyptian Exchange will fail to cover its interest expense from operating profit in the next fiscal year (EBIT < interest expense). The sample has 166 firms and 949 firm-years, from fiscal years 2020 to 2025.

## Main results

The final model is a calibrated Random Forest, tested on the two years 2024 and 2025 together (314 firm-years, 47 distressed). Every year is predicted by a model trained only on earlier years.

| Method | ROC-AUC | PR-AUC |
|---|---|---|
| **Final model (Random Forest)** | **0.852** | **0.570** |
| XGBoost, same predictors | 0.827 | 0.542 |
| Logistic regression | 0.761 | 0.444 |
| Last year's status repeats | 0.734 | 0.387 |
| Altman Z″-score | 0.670 | 0.314 |

The lead over XGBoost is within the margin of error; both are reported in full in `results/final_pooled_bootstrap.csv`.

## Repository structure

| Component | Content |
|---|---|
| `notebooks/` | Seven Jupyter notebooks, in the order they run: exploration (01, 02), cleaning (03), models (04 to 06) and final model (07) |
| `src/` | Shared preparation code and scripts for the full run, the dashboard and data updates |
| `dashboard/` | Stand-alone dashboard (`index.html`) and the result files it shows |
| `data/` | Raw dataset, cleaned dataset, prepared tables, sector map and update template |
| `results/` | Predictions, evaluation tables, bootstrap intervals and figures |
| `docs/` | Feature dictionary, reproducibility notes, decisions log and stage logs |
| `requirements.txt` | Exact package versions |

## How to run

1. Install Python 3.13 and the packages: `pip install -r requirements.txt`
2. Run everything from the repository root: `python src/run_all.py`

The run takes about seven minutes. It ends by comparing every result file with the saved reference and lists any difference. More detail is in [docs/reproducibility.md](docs/reproducibility.md).

The dataset is described in [data/README.md](data/README.md). The repository is public so that the thesis can be examined. The company figures come from a licensed provider and are **not** free to reuse; see the terms below.

To see the dashboard, download the repository and open `dashboard/index.html` in a browser. No installation is needed.

## What can be reproduced

- **Code and results:** with the dataset in `data/raw/`, the scripts reproduce the reported results. Another operating system can change some XGBoost values slightly.
- **Data collection:** collecting the figures again from the provider may not give identical values, because statements can be restated or updated after October 2026. The saved raw file and its fingerprint (see `data/README.md`) are the reference.

## Terms

- **Company data** (`data/`, and the company figures shown in `results/` and `dashboard/`): collected from StockAnalysis, with data by S&P Global Market Intelligence. All rights remain with the provider. The files are here for academic examination only. Please do not copy, share or reuse them. They may be removed after the examination.
- **Code:** no open-source licence has been granted. It can be read and run to examine the thesis.

## Use

This is a research tool, not investment advice. A high rating means that a firm resembles firms that later failed to cover their interest. It does not mean that the firm will go bankrupt.
