"""Dashboard data for the yearly validation view and the interest-rate scenario.
Run from the repository root after 07_final_model.ipynb:  python src/dashboard_scenarios.py

Uses the final model exactly as in notebook 07 (same variables, settings, seed, calibration and tiers). Nothing is re-chosen here.

Writes  dashboard/validation.csv      one row per company and tested year: rating given beforehand and what happened
        dashboard/year_summary.csv    results and rating cut-offs for each tested year
        dashboard/rate_scores.csv     probability of distress in 2026 at each interest-rate change from -10 to +15 points
        dashboard/inflation_base.csv  FY2025 figures needed for the cost-inflation calculation

Rate scenario: interest = FY2025 interest + change x FY2025 debt (never below zero). Every variable that depends on interest is
recalculated (coverage, coverage margin and its change, interest / assets, rate paid, current status) and the company is scored
again. EBIT, debt, retained earnings and the market value stay at their FY2025 values."""
import os
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])  # paths are relative to the repository root
import os
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from prep import prepare_window
SEED, HIGH = 42, 0.50
os.makedirs("dashboard", exist_ok=True)

def distance(EBIT, TA, debt, interest):
    """Distance-to-distress variables, as in notebook 07."""
    return pd.DataFrame({"cov_margin": (EBIT - interest) / TA,
                         "icr_c": pd.Series(np.where(interest > 0, EBIT / interest.replace(0, np.nan), 10.0), index=EBIT.index).clip(-5, 10),
                         "int_burden": interest / TA, "implied_rate": np.where(debt.fillna(0) > 0, interest / debt, 0.0)})

base = pd.read_csv("data/clean_base.csv").sort_values(["ticker", "year"]).reset_index(drop=True)
prev = base[["ticker", "year", "EBITTA", "RETA", "WCTA", "debt/TA", "revenue", "lnMcap"]].copy(); prev["year"] += 1
base = base.merge(prev, on=["ticker", "year"], how="left", suffixes=("", "_prev"), indicator="has_prev")
base["has_prev"] = (base["has_prev"] == "both").astype(int)
for new, col in [("d_EBITTA", "EBITTA"), ("d_RETA", "RETA"), ("d_WCTA", "WCTA"), ("d_debtTA", "debt/TA"), ("d_lnMcap", "lnMcap")]:
    base[new] = base[col] - base[f"{col}_prev"]
base["sales_growth"] = np.where(base["revenue_prev"] > 0, base["revenue"] / base["revenue_prev"] - 1, np.nan)
rule = base["interest_rule_applied"].fillna(0).astype(bool)
base["int0"] = base["int_exp"].fillna(0).where(~rule)
DIST = ["cov_margin", "icr_c", "int_burden", "implied_rate", "d_cov_margin"]
base[DIST[:4]] = distance(base["EBIT"], base["TA"], base["debt"], base["int0"])[DIST[:4]]
base.loc[rule, ["icr_c", "implied_rate"]] = np.nan
p = base[["ticker", "year", "cov_margin"]].assign(year=base["year"] + 1)
base = base.merge(p, on=["ticker", "year"], how="left", suffixes=("", "_prev"))
base["d_cov_margin"] = base["cov_margin"] - base["cov_margin_prev"]
FINAL = ["WCTA", "RETA", "EBITTA", "(TA-TL)/TL", "debt/TA", "neg_equity", "lnMcap", "MVETL", "COVID", "CPI_infl",
         "d_EBITTA", "d_RETA", "d_WCTA", "d_debtTA", "sales_growth", "d_lnMcap", "FD_t"] + DIST
dyn = base[(base["in_model_sample"] == 1) & (base["has_prev"] == 1)].copy()
dyn["FD_next"] = dyn["FD_next"].astype(int); dyn["FD_t"] = dyn["FD_t"].astype(int)
LAST = int(base["year"].max())
score = base[(base["year"] == LAST) & (base["has_prev"] == 1)].copy().reset_index(drop=True); score["FD_t"] = score["FD_t"].astype(int)

def fit(train, rows):
    """Train exactly as notebook 07 does (the missing-value flags depend on both tables); returns a scorer for `rows` or changed copies of it."""
    train = train.reset_index(drop=True); a, _, f = prepare_window(train, rows.reset_index(drop=True), FINAL); cols = f["model_cols"]
    m = RandomForestClassifier(n_estimators=500, max_depth=5, max_features="sqrt", class_weight="balanced", random_state=SEED,
                               n_jobs=-1).fit(a[cols].reset_index(drop=True), train["FD_next"])
    def scorer(r):
        b = prepare_window(train, r.reset_index(drop=True), FINAL)[1]
        return m.predict_proba(b.reindex(columns=cols, fill_value=0).reset_index(drop=True))[:, 1]
    return scorer
logit = lambda q: np.log(np.clip(q, 1e-4, 1 - 1e-4) / (1 - np.clip(q, 1e-4, 1 - 1e-4)))
platt = lambda q, y: LogisticRegression(C=1e6, max_iter=1000).fit(logit(np.asarray(q)).reshape(-1, 1), np.asarray(y))
apply = lambda c, q: c.predict_proba(logit(np.asarray(q)).reshape(-1, 1))[:, 1]
def watch_line(pc, y):
    pc, y = np.asarray(pc), np.asarray(y)
    for t in np.sort(np.unique(pc))[::-1]:
        if y[pc >= t].sum() >= 0.80 * y.sum(): return float(min(t, HIGH))
rate = lambda q, w: np.where(q >= HIGH, "High risk", np.where(q >= w, "Watch", "Low risk"))

# 1. tested years ------------------------------------------------------------------------------------------------------
oos = []
for y in range(2022, LAST):
    tr, te = dyn[dyn["year"] < y], dyn[dyn["year"] == y]
    oos.append(te[["ticker", "company", "sector", "year", "FD_t", "FD_next"]].assign(p_raw=fit(tr, te)(te)))
oos = pd.concat(oos, ignore_index=True)
ref = pd.read_csv("results/final_oos_predictions.csv")
assert np.allclose(oos.merge(ref, on=["ticker", "year"])["p_raw_x"], oos.merge(ref, on=["ticker", "year"])["p_raw_y"]), "differs from notebook 07"
rows, summ = [], []
nxt = base[["ticker", "year", "EBIT", "int_exp", "fin_ccy"]].assign(year=base["year"] - 1).rename(columns={"EBIT": "EBIT_out", "int_exp": "int_out"})
for y in range(2023, LAST):
    c, t = oos[oos["year"] < y], oos[oos["year"] == y].copy()
    cal = platt(c["p_raw"], c["FD_next"]); w = watch_line(apply(cal, c["p_raw"]), c["FD_next"])
    t["p"] = apply(cal, t["p_raw"]); t["rating"] = rate(t["p"], w); f = t["rating"] != "Low risk"; d = t["FD_next"] == 1; h = t["FD_t"] == 0
    t["result"] = np.select([f & d, f & ~d, ~f & d], ["Caught", "False alarm", "Missed"], "Correctly low")
    rows.append(t.merge(nxt, on=["ticker", "year"], how="left"))
    summ.append(dict(year=y + 1, watch_line=round(w, 4), high_line=HIGH, companies=len(t), distressed=int(d.sum()), flagged=int(f.sum()), caught=int((f & d).sum()),
                     missed=int((~f & d).sum()), false_alarm=int((f & ~d).sum()), new_cases=int((d & h).sum()), new_caught=int((d & h & f).sum()),
                     roc_auc=round(roc_auc_score(t["FD_next"], t["p"]), 3), pr_auc=round(average_precision_score(t["FD_next"], t["p"]), 3),
                     trained_on=f"FY{dyn['year'].min()} to FY{y - 1}"))
V = pd.concat(rows, ignore_index=True)
cal = platt(oos["p_raw"], oos["FD_next"]); w = watch_line(apply(cal, oos["p_raw"]), oos["FD_next"])
summ.append(dict(year=LAST + 1, watch_line=round(w, 4), high_line=HIGH, companies=len(score), trained_on=f"FY{dyn['year'].min()} to FY{LAST - 1}"))
val = pd.DataFrame(dict(key=V["ticker"] + "|" + (V["year"] + 1).astype(str), year=V["year"] + 1, ticker=V["ticker"], company=V["company"], sector=V["sector"],
                        before=np.where(V["FD_t"] == 1, "Distressed", "Covered"), probability=V["p"].round(4), rating=V["rating"],
                        EBIT_m=V["EBIT_out"].round(2), interest_m=V["int_out"].round(2), actual=np.where(V["FD_next"] == 1, "Distressed", "Covered"),
                        result=V["result"]))
# the coming year: predictions, plus the outcomes already entered in data/raw/real_2026_test_to_fill.xlsx
now = pd.read_csv("results/final_2026_scores.csv").set_index("ticker").reindex(score["ticker"]).reset_index()
END = {3: f"31 March {LAST + 2}", 6: f"30 June {LAST + 1}", 8: f"31 August {LAST + 1}", 12: f"31 December {LAST + 1}"}  # financial year ends
n = pd.DataFrame(dict(key=now["ticker"] + f"|{LAST + 1}", year=LAST + 1, ticker=now["ticker"], company=score["company"], sector=score["sector"],
                      before=np.where(score["FD_t"] == 1, "Distressed", "Covered"), probability=now["p_cal"].round(4), rating=rate(now["p_cal"], w),
                      year_end=score["month_end_f"].astype(int).map(END)))
if LAST == 2025 and os.path.exists("data/raw/real_2026_test_to_fill.xlsx"):
    x = pd.read_excel("data/raw/real_2026_test_to_fill.xlsx", sheet_name="FY2026 outcomes").set_index("ticker")
    n["EBIT_m"] = n["ticker"].map(pd.to_numeric(x["FY2026_EBIT"], errors="coerce")); n["interest_m"] = n["ticker"].map(pd.to_numeric(x["FY2026_interest_expense"], errors="coerce").abs())
    k = n["EBIT_m"].notna() & n["interest_m"].notna(); d = (n["interest_m"] > 0) & (n["EBIT_m"] < n["interest_m"]); f = n["rating"] != "Low risk"
    n.loc[k, "actual"] = np.where(d[k], "Distressed", "Covered")
    n.loc[k, "result"] = np.select([f[k] & d[k], f[k] & ~d[k], ~f[k] & d[k]], ["Caught", "False alarm", "Missed"], "Correctly low")
# red and green flags: fixed rules on the statements and the rating given before the outcome (nothing fitted)
#   Red   = rated high risk, or rated watch with interest cover below 1.5
#   Green = rated low risk, EBIT positive, cover of 3 or more (or no debt), not distressed in the last three years, assets above liabilities
allv = pd.concat([val, n], ignore_index=True); fy = allv["year"] - 1
look = lambda col, back=0: pd.Series(base.set_index(["ticker", "year"])[col].reindex(pd.MultiIndex.from_arrays([allv["ticker"], fy - back])).values, index=allv.index)
E_, I_, D_ = look("EBIT"), look("int_exp").fillna(0), look("debt").fillna(0)
cover = E_ / I_.where(I_ > 0)
past = sum(look("FD_t", k).fillna(0) for k in range(3))
unpaid = (look("FD_t") == 1) & ~(I_ > 0)                                        # distressed under the interest evidence rule
red = (allv["rating"] == "High risk") | ((allv["rating"] == "Watch") & ((cover < 1.5) | unpaid))
green = (allv["rating"] == "Low risk") & (E_ > 0) & ((cover >= 3) | ((I_ <= 0) & (D_ <= 0))) & (past == 0) & (look("TA") > look("TL"))
allv["flag"] = np.select([red, green], ["Red", "Green"], "None")
allv.to_csv("dashboard/validation.csv", index=False)
print(allv.groupby(["year", "flag"])["actual"].agg(companies="size", distressed=lambda v: (v == "Distressed").sum()).to_string())
S = pd.DataFrame(summ); ints = [c for c in S if c not in ("watch_line", "high_line", "roc_auc", "pr_auc", "trained_on")]; S[ints] = S[ints].astype("Int64")
S.to_csv("dashboard/year_summary.csv", index=False)

# 2. interest-rate scenario --------------------------------------------------------------------------------------------
final = fit(dyn, score); out = score[["ticker"]].copy()
for pp in range(-10, 16):
    s = score.copy(); s["int0"] = (s["int0"].fillna(0) + pp / 100 * s["debt"].fillna(0)).clip(lower=0) if pp else s["int0"].fillna(0)
    s[DIST[:4]] = distance(s["EBIT"], s["TA"], s["debt"], s["int0"])[DIST[:4]]; s["d_cov_margin"] = s["cov_margin"] - s["cov_margin_prev"]
    if pp: s["FD_t"] = ((s["int0"] > 0) & (s["EBIT"] < s["int0"])).astype(int)
    out[f"p{pp}".replace("-", "m")] = apply(cal, final(s)).round(4)
r26 = pd.read_csv("results/final_2026_scores.csv").set_index("ticker")["p_cal"]
assert np.allclose(out.set_index("ticker")["p0"], r26.reindex(out["ticker"]), atol=6e-5), "no-change column differs from the 2026 list"
out.to_csv("dashboard/rate_scores.csv", index=False)

# 3. cost inflation ----------------------------------------------------------------------------------------------------
pd.DataFrame(dict(ticker=score["ticker"], revenue_m=score["revenue"].round(2), EBITDA_m=score["EBITDA"].round(2),
                  cash_costs_m=(score["revenue"] - score["EBITDA"]).clip(lower=0).round(2))).to_csv("dashboard/inflation_base.csv", index=False)
print(S.T.to_string()); print("Saved dashboard/validation.csv, year_summary.csv, rate_scores.csv, inflation_base.csv")
