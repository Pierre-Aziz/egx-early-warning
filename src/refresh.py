"""Refreshable early-warning pipeline: the parts that can run between full re-runs.

Run from the repository root (needs an internet connection; uses only the Python standard library + pandas):

    python src/refresh.py macro
        Downloads Egypt's inflation, real GDP growth and the official exchange rate from the free World Bank API,
        saves them to data/updates/macro_worldbank_<date>.csv, compares them with the values the model uses
        (data/clean_base.csv), and adds the latest World Bank values to dashboard/economy.csv as extra columns.
        The model's own inputs are NOT changed: a revised value only enters the model if 03_cleaning.ipynb is
        updated and run_all.py is re-run (a decision to record in the log).

    python src/refresh.py quarterly data/updates/<file>.csv
        Takes the latest published results (template: data/updates/TEMPLATE_quarterly.csv, one row per firm with
        trailing-12-month EBIT and interest expense) and checks each firm's provisional status (EBIT below interest)
        against its 2026 tier. Writes results/refresh_quarterly_<date>.csv and dashboard/refresh.csv.
        These are unaudited interim figures: the check is preliminary and never changes the model.

    Full annual refresh (when FY2026 statements are out, March-April 2027):
        add the FY2026 rows to the raw data and run  python src/run_all.py : notebook 07 detects the newest year and
        scores the 2027 list with the same model settings, calibration and tiers.
"""
import os
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])  # paths are relative to the repository root
import json
import os
import sys
import urllib.request
from datetime import date

import pandas as pd

WB = "https://api.worldbank.org/v2/country/EGY/indicator/{code}?format=json&per_page=100&date=2018:2030"
INDICATORS = {
    "FP.CPI.TOTL.ZG": ("wb_inflation_pct", "CPI_infl"),        # inflation, consumer prices (annual %)
    "NY.GDP.MKTP.KD.ZG": ("wb_gdp_growth_pct", "RealGDP_growth"),  # GDP growth (annual %)
    "PA.NUS.FCRF": ("wb_egp_per_usd_avg", None),                # official exchange rate, period average (model uses year-end)
}


def fetch(code):
    """World Bank API with a browser-like header, three tries, then the plain-http address."""
    import time
    urls = [WB.format(code=code)] * 3 + [WB.format(code=code).replace("https://", "http://")]
    last = None
    for i, url in enumerate(urls):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (thesis macro refresh)", "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                payload = json.loads(r.read().decode("utf-8"))
            break
        except Exception as e:  # connection reset, timeout, etc.
            last = e
            time.sleep(2 * (i + 1))
    else:
        raise SystemExit(f"Could not reach the World Bank API ({last}). Nothing was changed. "
                         "Try again later, on another network, or download the CSV from data.worldbank.org.")
    if not isinstance(payload, list) or len(payload) < 2 or payload[1] is None:
        raise RuntimeError(f"World Bank API returned no data for {code}: {str(payload)[:200]}")
    return {int(x["date"]): x["value"] for x in payload[1] if x.get("value") is not None}


def macro():
    os.makedirs("data/updates", exist_ok=True)
    rows = {}
    for code, (col, _) in INDICATORS.items():
        for year, v in fetch(code).items():
            rows.setdefault(year, {"year": year})[col] = round(float(v), 4)
    wb = pd.DataFrame(sorted(rows.values(), key=lambda r: r["year"]))
    wb["retrieved"] = date.today().isoformat()
    out = f"data/updates/macro_worldbank_{date.today().isoformat()}.csv"
    wb.to_csv(out, index=False)
    print(f"saved {out}: years {wb['year'].min()}-{wb['year'].max()}")

    # compare with what the model uses
    base = pd.read_csv("data/clean_base.csv").groupby("year").first().reset_index()
    print("\nWorld Bank value vs value used in the model (differences of 0.1 or more are flagged):")
    for code, (col, model_col) in INDICATORS.items():
        if model_col is None or col not in wb:
            continue
        m = base[["year", model_col]].merge(wb[["year", col]], on="year", how="outer").sort_values("year")
        for _, r in m.iterrows():
            flag = ""
            if pd.notna(r[model_col]) and pd.notna(r[col]) and abs(r[model_col] - r[col]) >= 0.1:
                flag = "  <- differs (revision or other source)"
            if pd.isna(r[model_col]) and pd.notna(r[col]):
                flag = "  <- new value not in the model"
            print(f"  {col:20s} {int(r['year'])}: model {r[model_col]}, World Bank {r[col]}{flag}")

    # dashboard: add the latest World Bank values next to the model's values
    eco_path = "dashboard/economy.csv"
    if os.path.exists(eco_path):
        eco = pd.read_csv(eco_path).drop(columns=[c for c in ["wb_inflation_pct", "wb_gdp_growth_pct", "wb_egp_per_usd_avg", "retrieved"]
                                                  if c in pd.read_csv(eco_path).columns])
        eco = eco.merge(wb, on="year", how="outer").sort_values("year")
        eco.to_csv(eco_path, index=False)
        print(f"\nupdated {eco_path} (upload it to the dashboard's 'Egypt macro and distress rate' source)")


def quarterly(path):
    q = pd.read_csv(path)
    need = {"ticker", "period_end", "EBIT_ttm", "interest_ttm"}
    if not need <= set(q.columns):
        sys.exit(f"{path} needs the columns {sorted(need)} (see data/updates/TEMPLATE_quarterly.csv)")
    scores = pd.read_csv("results/final_2026_scores.csv")[["ticker", "company", "sector", "FD_t", "p_cal", "tier"]]
    d = scores.merge(q, on="ticker", how="inner")
    d["provisional_distressed"] = ((d["interest_ttm"] > 0) & (d["EBIT_ttm"] < d["interest_ttm"])).astype(int)
    d["coverage_ttm"] = (d["EBIT_ttm"] / d["interest_ttm"].where(d["interest_ttm"] > 0)).round(2)
    tier_name = {"red": "High risk", "amber": "Watch", "green": "Low risk"}
    d["tier"] = d["tier"].map(tier_name)
    d["reading"] = "consistent"
    d.loc[(d["tier"] == "Low risk") & (d["provisional_distressed"] == 1), "reading"] = "warning: low-risk firm already below the line"
    d.loc[(d["tier"] == "High risk") & (d["provisional_distressed"] == 0), "reading"] = "high-risk firm currently covering interest"
    os.makedirs("results", exist_ok=True)
    out = f"results/refresh_quarterly_{date.today().isoformat()}.csv"
    d.to_csv(out, index=False)
    d[["ticker", "company", "tier", "p_cal", "period_end", "EBIT_ttm", "interest_ttm", "coverage_ttm", "provisional_distressed", "reading"]] \
        .rename(columns={"p_cal": "probability_2026"}).to_csv("dashboard/refresh.csv", index=False)
    print(f"{len(d)} firms checked (of {len(q)} rows in {path}); saved {out} and dashboard/refresh.csv")
    print(d.groupby("tier")["provisional_distressed"].agg(["size", "sum"]).rename(columns={"size": "firms", "sum": "provisionally distressed"}))
    w = d[d["reading"].str.startswith("warning")]
    if len(w):
        print("\nLow-risk firms already below the line (check these first):")
        print(w[["ticker", "company", "period_end", "EBIT_ttm", "interest_ttm"]].to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "macro":
        macro()
    elif len(sys.argv) >= 3 and sys.argv[1] == "quarterly":
        quarterly(sys.argv[2])
    else:
        print(__doc__)
