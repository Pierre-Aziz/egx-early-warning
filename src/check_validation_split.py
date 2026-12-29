"""Check that no validation year was used to train the model that is scored on it.
Run from the repository root:  python src/check_validation_split.py
1. Refits each Random Forest on the training years only, scores the validation year and compares the result with the
   value saved by the notebooks. The value that would appear if the validation year were inside the training data is
   shown next to it.
2. Tests the final model without the refit on the validation year (training years only).
Writes docs/validation_split_check.csv."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from prep import prepare_window

STAGE_A = ["WCTA", "RETA", "EBITTA", "(TA-TL)/TL", "lnMcap", "debt/TA", "neg_equity", "CPI_infl"]
GROUP_E = ["WCTA", "RETA", "EBITTA", "(TA-TL)/TL", "debt/TA", "neg_equity", "lnMcap", "MVETL", "COVID", "CPI_infl",
           "d_EBITTA", "d_RETA", "d_WCTA", "d_debtTA", "sales_growth", "d_lnMcap", "FD_t"]
FINAL = GROUP_E + ["cov_margin", "icr_c", "int_burden", "implied_rate", "d_cov_margin"]
WINDOWS = {"W1": (2022, 2023), "W2": (2023, 2024)}   # validation year, test year


def random_forest(train, test, features):
    a, b, fit = prepare_window(train, test, features)
    cols = fit["model_cols"]
    model = RandomForestClassifier(n_estimators=500, max_depth=5, max_features="sqrt", class_weight="balanced",
                                   random_state=42, n_jobs=-1)
    model.fit(a[cols].reset_index(drop=True), train["FD_next"])
    return model.predict_proba(b[cols].reset_index(drop=True))[:, 1]


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p)).reshape(-1, 1)


keys = pd.concat([pd.read_csv("data/W2_train.csv"), pd.read_csv("data/W2_test.csv")])[["ticker", "year"]]
full = pd.read_csv("data/clean_base.csv").merge(keys, on=["ticker", "year"])
early = pd.read_csv("results/stageC_features.csv").merge(
    pd.read_csv("results/stageB_features.csv")[["ticker", "year", "d_EBITTA", "d_RETA", "d_WCTA", "d_debtTA", "sales_growth", "d_lnMcap"]],
    on=["ticker", "year"])
extra = [c for c in FINAL if c not in full.columns]
base_all = pd.read_csv("data/clean_base.csv")
prev = set(zip(base_all["ticker"], base_all["year"] + 1))
dyn = full.merge(early[["ticker", "year"] + extra], on=["ticker", "year"])
dyn = dyn[[k in prev for k in zip(dyn["ticker"], dyn["year"])]]

a = pd.read_csv("results/stageA_thresholds.csv")
b = pd.read_csv("results/stageC_fit_info.csv")
b = b[(b["model"] == "RF") & (b["mode"] == "single")]
rows = []
for stage, data, feats, name in (("Stage A", full, STAGE_A, None), ("Stage B (group E)", dyn, GROUP_E, "E (ref)"),
                                 ("Stage C (final model)", dyn, FINAL, "E+DIST")):
    for w, (val, test) in WINDOWS.items():
        train, valid = data[data["year"] < val], data[data["year"] == val]
        both = data[data["year"] <= val]
        y = valid["FD_next"]
        right = average_precision_score(y, random_forest(train.reset_index(drop=True), valid.reset_index(drop=True), feats))
        wrong = average_precision_score(y, random_forest(both.reset_index(drop=True), valid.reset_index(drop=True), feats))
        saved = (a[(a["window"] == w) & (a["model"] == "RF")]["val_PR_AUC"].iloc[0] if name is None
                 else b[b["window"].str.startswith(w) & (b["set"] == name)]["val_PR_AUC"].iloc[0])
        rows.append({"stage": stage, "window": w, "training_years": f"{train['year'].min()}-{train['year'].max()}",
                     "validation_year": val, "test_year": test, "saved_validation_PR_AUC": round(saved, 3),
                     "validation_year_excluded": round(right, 3), "if_it_were_included": round(wrong, 3),
                     "match": bool(abs(round(saved, 3) - round(right, 3)) < 0.0015)})
out = pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_csv("docs/validation_split_check.csv", index=False)

parts = []
for val, test in WINDOWS.values():
    train = dyn[dyn["year"] < val].reset_index(drop=True)
    valid, te = dyn[dyn["year"] == val].reset_index(drop=True), dyn[dyn["year"] == test].reset_index(drop=True)
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(logit(random_forest(train, valid, FINAL)), valid["FD_next"])
    parts.append(te.assign(p=platt.predict_proba(logit(random_forest(train, te, FINAL)))[:, 1]))
pool = pd.concat(parts)
pool = pool[pool["Z2"].notna()]
print(f"\nFinal model without the refit, both test years ({len(pool)} firm-years, {int(pool['FD_next'].sum())} distressed): "
      f"ROC-AUC {roc_auc_score(pool['FD_next'], pool['p']):.3f}, PR-AUC {average_precision_score(pool['FD_next'], pool['p']):.3f}")
assert out["match"].all(), "a saved validation score does not match"
print("OK: every saved validation score comes from a model that did not see the validation year.")
