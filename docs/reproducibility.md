# Reproducibility notes

**Environment.** Python 3.13.5 with the versions in `requirements.txt`. The versions used in the reported run are in `docs/logs/environment.txt`. On Windows, set `PYTHONUTF8=1` before running.

**Randomness.** All models and bootstrap samples use random seed 42.

**No look-ahead.** Medians, caps, scaling and class weights are learned from the training rows of each window only (`src/prep.py`).

| Window | Training statements | Validation year | Test statements | Predicts |
|---|---|---|---|---|
| W1 | 2020 to 2021 | 2022 | 2023 | 2024 |
| W2 | 2020 to 2022 | 2023 | 2024 | 2025 |

Cut-offs and settings are chosen on the validation year by models fitted on the training years only. The models are then refitted on the training and validation years together and score the test year once. Models that use changes over time start in 2021. `python src/check_validation_split.py` verifies this split (result in `docs/validation_split_check.csv`).

**Order of the pipeline**

| Step | File | Main output |
|---|---|---|
| 1 | `notebooks/01_eda_step1.ipynb`, `02_eda_rest.ipynb` | Tables and figures inside the notebooks |
| 2 | `notebooks/03_cleaning.ipynb` | `data/clean_base.csv`, `docs/decisions_log.md` |
| 3 | `notebooks/04_stageA_huy.ipynb` | `results/stageA_*.csv` |
| 4 | `notebooks/05_stageB.ipynb`, `src/stageB_group_bootstrap.py` | `results/stageB_*.csv` |
| 5 | `notebooks/06_stageC.ipynb` | `results/stageC_*.csv` |
| 6 | `notebooks/07_final_model.ipynb` | `results/final_*.csv` |
| 6b | `src/chapter5_checks.py`, `src/check_validation_split.py`, `src/label_sensitivity.py` | `results/ch5_*.csv`, `docs/validation_split_check.csv`, `results/label_sensitivity.csv` |
| 7 | `src/dashboard_scenarios.py`, `src/build_dashboard.py` | `dashboard/*.csv`, `dashboard/index.html` |

`python src/run_all.py` runs notebooks 03 to 07. The scripts in steps 4, 6b and 7 are run separately.

**Code and data.** The code reproduces the reported results from the saved raw file. Collecting the company figures again from the provider may give different values, because statements can be restated or updated. The raw file is identified by its MD5 in `data/README.md`.

**Checking a run.** `python src/run_all.py --check` compares every file in `results/` with `results/reference_manifest.json`, by value. Another operating system can change some XGBoost results slightly.

**Saved outputs.** The outputs shown in the notebooks and the files in `results/` come from the full run of 26 December 2026. The files of step 6b were added on 1 January 2027. The files were sorted into these folders afterwards, so some printed messages show the earlier file locations.
