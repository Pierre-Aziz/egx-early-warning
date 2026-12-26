"""Paired bootstrap of PR-AUC differences between Stage B predictor groups (RQ2).
Reads results/stageB_predictions.csv (written by 05_stageB.ipynb); writes results/stageB_group_bootstrap.csv.
Same design as Stage B: 1,000 resamples of the test firm-years, stratified by the outcome, seed 42.
Run from the repository root:  python src/stageB_group_bootstrap.py"""
import os
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])  # paths are relative to the repository root
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as ap

p = pd.read_csv("results/stageB_predictions.csv")
p = p[p["label"] == "FD_next"]
rng = np.random.default_rng(42)
PAIRS = [("A", "B", "full"), ("B", "C", "full"), ("BENCH+macro", "HUY+macro", "full"),
         ("C", "D", "dynamic"), ("D", "E", "dynamic"), ("C", "E", "dynamic")]
rows = []
for model in ["LR", "RF", "XGB"]:
    for a, b, sample in PAIRS:
        for w in p["window"].unique():
            x = p[(p.window == w) & (p["sample"] == sample) & (p.model == model)]
            A = x[x.block == a].set_index("ticker"); B = x[x.block == b].set_index("ticker")
            idx = A.index.intersection(B.index)
            y = A.loc[idx, "y"].to_numpy(); pa = A.loc[idx, "probability"].to_numpy(); pb = B.loc[idx, "probability"].to_numpy()
            pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
            d = []
            for _ in range(1000):
                i = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
                d.append(ap(y[i], pb[i]) - ap(y[i], pa[i]))
            rows.append(dict(window=w, model=model, sample=sample, comparison=f"{b} minus {a}",
                             PR_AUC_a=ap(y, pa), PR_AUC_b=ap(y, pb), difference=ap(y, pb) - ap(y, pa),
                             lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5), n=len(y), n_pos=int(y.sum())))
out = pd.DataFrame(rows)
out.to_csv("results/stageB_group_bootstrap.csv", index=False)
print(out.round(3).to_string(index=False))
