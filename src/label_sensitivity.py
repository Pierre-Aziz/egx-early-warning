"""Final model with the three known label errors corrected (Sections 4.3 and 5.4.5 of the thesis).
Runs the modelling cells of notebooks/07_final_model.ipynb twice, with the original and with the corrected labels.
Corrections: EPPK 2025 and DAPH 2025 become distressed (interest was blank in the source), PRCL 2021 becomes healthy.
Run from the repository root:  python src/label_sensitivity.py      Writes results/label_sensitivity.csv."""
import contextlib, io, json, os, re, sys, warnings
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1]); sys.path.insert(0, "src"); warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import pandas as pd
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc

nb = json.load(open("notebooks/07_final_model.ipynb", encoding="utf-8"))
CELLS = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"][1:]   # the first cell only sets the folder


def set_label(base, ticker, year, value, interest):
    """Change one label, and the next-year outcome of the same firm's previous statement."""
    now, before = (base.ticker == ticker) & (base.year == year), (base.ticker == ticker) & (base.year == year - 1)
    assert now.sum() == 1
    base.loc[now, ["FD_t", "interest_rule_applied", "int_exp"]] = [value, 0, interest]
    if before.sum():
        base.loc[before, "FD_next"] = value
        base.loc[before, "new_distress"] = float(value) if base.loc[before, "FD_t"].item() == 0 else float("nan")
    return base


def corrected(base):
    base = set_label(base, "EPPK", 2025, 1, 3.087)
    base = set_label(base, "DAPH", 2025, 1, 19.96)
    return set_label(base, "PRCL", 2021, 0, 0.0)


def run(relabel):
    g = {}
    for i, s in enumerate(CELLS[:5]):                       # up to calibration and tiers; nothing is saved
        s = re.sub(r"^from IPython.*$", "", s, flags=re.M).replace("to_csv(", "to_string and (lambda *a, **k: None)(")
        if i == 1:
            s = s.replace(".reset_index(drop=True)\nprev = base", ".reset_index(drop=True)\nbase = RELABEL(base)\nprev = base", 1)
            s = re.sub(r'chk = pd.read_csv\("results/stageC_features.csv"\).*?print\("Features identical[^\n]*\n', "", s, flags=re.S)
            assert "RELABEL" in s
        if i == 2: s = s.split('sc = pd.read_csv("results/stageC_predictions.csv")')[0]
        if i == 4: s = s.split("fig, ax")[0]
        with contextlib.redirect_stdout(io.StringIO()): exec(s, g)
        if i == 0: g["display"], g["RELABEL"] = (lambda *a, **k: None), relabel
    t = g["T"]; t = t[t.Z2.notna()]; h = t[t.FD_t == 0]
    return {"firm_years": len(t), "distressed": int(t.FD_next.sum()), "ROC_AUC": auc(t.FD_next, t.p_cal), "PR_AUC": ap(t.FD_next, t.p_cal),
            "healthy_ROC_AUC": auc(h.FD_next, h.p_cal), "healthy_PR_AUC": ap(h.FD_next, h.p_cal)}


out = pd.DataFrame([{"labels": "original", **run(lambda b: b)}, {"labels": "three corrected", **run(corrected)}])
out.to_csv("results/label_sensitivity.csv", index=False); print(out.round(3).to_string(index=False))
