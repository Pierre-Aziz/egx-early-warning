"""Extra comparisons reported in Chapter 5. Run from the repository root:  python src/chapter5_checks.py
1. Paired bootstrap differences between models, and between early-warning sets, on each test year (Sections 5.2 and 5.3).
2. Stability of the final model's SHAP ranking between the two windows (Section 5.4.4).
3. Alert tiers by current status, with precision, recall and F1 of the alerts (Section 5.4.3), and Brier score changes (5.4.2).
Same bootstrap design as Stages B and C: 1,000 resamples of the test firms, stratified by the outcome, seed 42.
Comparisons already saved by the notebooks (Random Forest against the yardsticks in stageB_bootstrap.csv; the selected
early-warning set of each window in stageC_bootstrap.csv) are not repeated here, so each interval has one source.
Writes results/ch5_paired_differences.csv, ch5_final_shap_stability.csv, ch5_alerts.csv and ch5_brier_change.csv."""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT); sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd, shap
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
from prep import prepare_window

REPS = 1000
rows = []
def paired(y, a, b, seed=42):
    """a minus b, in PR-AUC and ROC-AUC, on the same resampled firms"""
    rng = np.random.default_rng(seed); pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]; d = []
    for _ in range(REPS):
        i = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        d.append((ap(y[i], a[i]) - ap(y[i], b[i]), auc(y[i], a[i]) - auc(y[i], b[i])))
    d = np.array(d); lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
    return {"PR_AUC": (ap(y, a), ap(y, b), lo[0], hi[0]), "ROC_AUC": (auc(y, a), auc(y, b), lo[1], hi[1])}
def add(section, window, subset, na, nb, y, a, b):
    for m, (va, vb, lo, hi) in paired(np.asarray(y), np.asarray(a), np.asarray(b)).items():
        rows.append({"section": section, "window": window, "subset": subset, "first": na, "second": nb, "metric": m, "first_value": va,
                     "second_value": vb, "difference": va - vb, "lo": lo, "hi": hi, "reliable": bool(lo > 0 or hi < 0), "n": len(y), "n_pos": int(np.sum(y))})

# 1a. Stage A models
A = pd.read_csv("results/stageA_predictions.csv")
pc = "probability" if "probability" in A.columns else [c for c in A.columns if c.startswith("prob")][0]
for w, g in A.groupby("window"):
    t = g.pivot_table(index="ticker", columns="model", values=pc); y = g.groupby("ticker")["y" if "y" in g else "FD_next"].first().loc[t.index]
    for a, b in (("RF", "XGB"), ("RF", "LR"), ("RF", "CART"), ("XGB", "LR"), ("XGB", "CART"), ("RF", "SVM"), ("RF", "MLP")): add("5.1", w[:2], "all", a, b, y, t[a], t[b])
# 1b. Group E models and yardsticks
P = pd.read_csv("results/stageB_predictions.csv")
P = P[(P["label"] == "FD_next") & (P["sample"] == "dynamic") & (P["block"] == "E") & P["Z2"].notna()]
for w, g in P.groupby("window"):
    t = g.pivot_table(index="ticker", columns="model", values="probability"); f = g.groupby("ticker")[["y", "FD_t", "Z2"]].first().loc[t.index]
    t["Persistence"] = f["FD_t"]; t["Z"] = -f["Z2"]
    for a, b in (("RF", "XGB"), ("RF", "LR"), ("RF", "LGBM"), ("XGB", "LR"), ("XGB", "LGBM"), ("LR", "LGBM")): add("5.2.1", w[:2], "all", a, b, f["y"], t[a], t[b])
    for a in ("RF", "XGB", "LR", "LGBM"):
        for b in ("Persistence", "Z") if a != "RF" else (): add("5.2.1", w[:2], "all", a, b, f["y"], t[a], t[b])
    h = f["FD_t"] == 0
    for a in ("XGB", "LR", "LGBM"): add("5.2.1", w[:2], "healthy", a, "Z", f["y"][h], t[a][h], t["Z"][h])
# 1c. Early-warning sets (Random Forest), against group E as a single model
C = pd.read_csv("results/stageC_predictions.csv"); C = C[(C["model"] == "RF")]
C["cfg"] = C["set"].str.replace(" (ref)", "", regex=False) + "/" + C["mode"]
for w, g in C.groupby("window"):
    f = g.groupby("ticker")[["y", "FD_t", "Z2"]].first(); t = g.pivot_table(index="ticker", columns="cfg", values="probability").loc[f.index]
    for name, k in (("all", f["Z2"].notna()), ("healthy", f["Z2"].notna() & (f["FD_t"] == 0)), ("distressed", f["Z2"].notna() & (f["FD_t"] == 1))):
        for c in t.columns:
            if c not in ("E/single", {"W1": "E+DIST/split", "W2": "E+DIST/single"}[w[:2]]): add("5.3", w[:2], name, c, "E/single", f["y"][k], t[c][k], t["E/single"][k])
        add("5.3", w[:2], name, "E+DIST/split", "E+DIST/single", f["y"][k], t["E+DIST/split"][k], t["E+DIST/single"][k])
D = pd.DataFrame(rows); D.to_csv("results/ch5_paired_differences.csv", index=False)

# 2. SHAP stability of the final model
GROUP_E = ["WCTA", "RETA", "EBITTA", "(TA-TL)/TL", "debt/TA", "neg_equity", "lnMcap", "MVETL", "COVID", "CPI_infl",
           "d_EBITTA", "d_RETA", "d_WCTA", "d_debtTA", "sales_growth", "d_lnMcap", "FD_t"]
FINAL = GROUP_E + ["cov_margin", "icr_c", "int_burden", "implied_rate", "d_cov_margin"]
keys = pd.concat([pd.read_csv("data/W2_train.csv"), pd.read_csv("data/W2_test.csv")])[["ticker", "year"]]
base = pd.read_csv("data/clean_base.csv"); full = base.merge(keys, on=["ticker", "year"])
early = pd.read_csv("results/stageC_features.csv").merge(
    pd.read_csv("results/stageB_features.csv")[["ticker", "year", "d_EBITTA", "d_RETA", "d_WCTA", "d_debtTA", "sales_growth", "d_lnMcap"]], on=["ticker", "year"])
dyn = full.merge(early[["ticker", "year"] + [c for c in FINAL if c not in full.columns]], on=["ticker", "year"])
prev = set(zip(base["ticker"], base["year"] + 1)); dyn = dyn[[k in prev for k in zip(dyn["ticker"], dyn["year"])]]
imp = {}; saved = pd.read_csv("results/stageC_predictions.csv")
saved = saved[(saved["model"] == "RF") & (saved["set"] == "E+DIST") & (saved["mode"] == "single")].set_index(["ticker", "year"])["probability"]
for w, test in (("W1", 2023), ("W2", 2024)):
    tr, te = dyn[dyn["year"] < test].reset_index(drop=True), dyn[dyn["year"] == test].reset_index(drop=True)
    a, b, fit = prepare_window(tr, te, FINAL); cols = fit["model_cols"]
    m = RandomForestClassifier(n_estimators=500, max_depth=5, max_features="sqrt", class_weight="balanced", random_state=42, n_jobs=-1).fit(a[cols], tr["FD_next"])
    gap = np.abs(m.predict_proba(b[cols])[:, 1] - saved.loc[list(zip(te["ticker"], te["year"]))].to_numpy()).max()
    print(w, "largest gap to the saved test scores:", round(float(gap), 6)); assert gap < 1e-3
    sv = shap.TreeExplainer(m).shap_values(b[cols]); sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if np.ndim(sv) == 3 else sv)
    imp[w] = pd.Series(np.abs(sv).mean(0), index=cols)
S = pd.DataFrame(imp).dropna(); S["rank_W1"], S["rank_W2"] = S["W1"].rank(ascending=False), S["W2"].rank(ascending=False)
S = S.sort_values("rank_W2"); S.index.name = "feature"
rho = spearmanr(S["W1"], S["W2"]).correlation; S["spearman"] = rho; S.to_csv("results/ch5_final_shap_stability.csv")
print("final model SHAP rank correlation W1/W2:", round(rho, 3), "| features", len(S)); print(S.head(12).round(3).to_string())

# 3. Alerts by current status, and calibration
O = pd.read_csv("results/final_oos_predictions.csv"); O = O[O["tier"].notna()]
print(O.groupby(["window", "tier", "FD_t"])["FD_next"].agg(["size", "sum"]).to_string())
al = []
for w, g in list(O.groupby("window")) + [("both", O)]:
    for name, flag in (("high", g["tier"] == "red"), ("high+watch", g["tier"] != "green")):
        for sub, k in (("all", g["FD_t"] >= 0), ("healthy", g["FD_t"] == 0), ("distressed", g["FD_t"] == 1)):
            tp, fl, ps = int((flag & k & (g["FD_next"] == 1)).sum()), int((flag & k).sum()), int((k & (g["FD_next"] == 1)).sum())
            al.append({"window": w, "alert": name, "firms": sub, "n": int(k.sum()), "flagged": fl, "caught": tp, "distressed_next": ps,
                       "precision": tp / fl if fl else np.nan, "recall": tp / ps, "F1": 2 * tp / (fl + ps)})
al = pd.DataFrame(al); al.to_csv("results/ch5_alerts.csv", index=False); print(al.round(3).to_string())
br = []
for w, g in O.groupby("window"):
    rng = np.random.default_rng(42); y = g["FD_next"].to_numpy(); e = (g["p_cal"].to_numpy() - y) ** 2 - (g["p_raw"].to_numpy() - y) ** 2
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    d = [e[np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]].mean() for _ in range(REPS)]
    br.append({"window": w, "raw": ((g["p_raw"] - y) ** 2).mean(), "calibrated": ((g["p_cal"] - y) ** 2).mean(), "change": e.mean(),
               "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5), "mean_raw": g["p_raw"].mean(), "mean_calibrated": g["p_cal"].mean(), "observed": y.mean()})
br = pd.DataFrame(br); br.to_csv("results/ch5_brier_change.csv", index=False); print(br.round(4).to_string())
print(D[["section", "window", "subset", "first", "second", "metric", "first_value", "second_value", "difference", "lo", "hi", "reliable", "n", "n_pos"]].round(3).to_string())
