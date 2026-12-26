"""Real 2026 test: compares the 2026 list with FY2026 outcomes of June/August year-end firms.
Run from the repository root after filling data/raw/real_2026_test_to_fill.xlsx:  python src/real_2026_test.py"""
import os
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])  # paths are relative to the repository root
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
d = pd.read_excel("data/raw/real_2026_test_to_fill.xlsx", sheet_name="FY2026 outcomes")
d = d.dropna(subset=["FY2026_EBIT", "FY2026_interest_expense"]).copy()
d["interest"] = pd.to_numeric(d["FY2026_interest_expense"]).abs()
d["EBIT"] = pd.to_numeric(d["FY2026_EBIT"])
d["FD_2026"] = ((d["interest"] > 0) & (d["EBIT"] < d["interest"])).astype(int)
d["FD_2025"] = d["status_FY2025 (1=distressed)"].astype(int)
p = d["2026 probability"]
print(f"Firms with FY2026 data: {len(d)}; distressed in 2026: {d.FD_2026.sum()} "
      f"(new: {((d.FD_2025 == 0) & (d.FD_2026 == 1)).sum()}, recovered: {((d.FD_2025 == 1) & (d.FD_2026 == 0)).sum()})")
if 0 < d.FD_2026.sum() < len(d):
    print(f"ROC-AUC {roc_auc_score(d.FD_2026, p):.3f}   PR-AUC {average_precision_score(d.FD_2026, p):.3f}   "
          f"(distress rate {d.FD_2026.mean():.3f})")
    pers = d.FD_2025
    print(f"Persistence: ROC-AUC {roc_auc_score(d.FD_2026, pers):.3f}")
t = d.groupby("2026 tier").agg(firms=("ticker", "size"), distressed=("FD_2026", "sum"))
t["rate"] = (t.distressed / t.firms).round(3)
print(t.reindex(["high risk", "watch", "low risk"]).dropna(how="all"))
d[["ticker", "company", "2026 tier", "2026 probability", "FD_2025", "EBIT", "interest", "FD_2026"]].to_csv(
    "results/real_2026_test.csv", index=False)
print("Saved results/real_2026_test.csv")
