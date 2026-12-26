"""Re-run the whole analysis in order and check that earlier results did not change.

Usage (from the repository root):
    python src/run_all.py            # run 03 -> 07, split the logs, compare results with the saved reference
    python src/run_all.py --check    # only compare the current results with the saved reference
    python src/run_all.py --freeze   # save the current results as the new reference (after an approved change)

What it does
1. Runs 03_cleaning -> 04_stageA_huy -> 05_stageB -> 06_stageC -> 07_final_model, each in place.
2. Splits docs/decisions_log.md into one log per stage in docs/logs/ (03_cleaning.md, 04_stageA.md, 05_stageB.md, 06_stageC.md).
   A stage file is only rewritten when its section is present, so re-running 03 alone can no longer lose a stage's log.
   07 writes docs/logs/07_final.md itself.
3. Compares every results/*.csv with results/reference_manifest.json (values, not file dates), so any change in an
   earlier stage is reported instead of passing silently.
4. Writes docs/logs/environment.txt with the exact package versions used.
"""
import os
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])  # paths are relative to the repository root
import sys, json, glob, os, re, platform, hashlib
from importlib import metadata

import numpy as np
import pandas as pd

ORDER = ["03_cleaning.ipynb", "04_stageA_huy.ipynb", "05_stageB.ipynb", "06_stageC.ipynb", "07_final_model.ipynb"]
SECTIONS = {"04_stageA.md": "## Stage A:", "05_stageB.md": "## Stage B:", "06_stageC.md": "## Stage C:"}
MANIFEST = "results/reference_manifest.json"
PACKAGES = ["pandas", "numpy", "scipy", "scikit-learn", "xgboost", "lightgbm", "shap", "statsmodels", "matplotlib",
            "nbformat", "nbconvert", "ipykernel"]


def run_notebooks():
    import nbformat
    from nbconvert.preprocessors import ExecutePreprocessor
    for nb_name in ORDER:
        print(f"running {nb_name} ...", flush=True)
        nb_name = f"notebooks/{nb_name}"
        nb = nbformat.read(nb_name, as_version=4)
        ExecutePreprocessor(timeout=3600, kernel_name="python3").preprocess(nb, {"metadata": {"path": "."}})
        nbformat.write(nb, nb_name)
        split_logs()


def split_logs():
    os.makedirs("docs/logs", exist_ok=True)
    text = open("docs/decisions_log.md", encoding="utf-8").read()
    starts = sorted((text.find(h), f) for f, h in SECTIONS.items() if text.find(h) >= 0)
    cut = starts[0][0] if starts else len(text)
    open("docs/logs/03_cleaning.md", "w", encoding="utf-8").write(text[:cut].rstrip() + "\n")
    for i, (pos, fname) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(text)
        open(f"docs/logs/{fname}", "w", encoding="utf-8").write(text[pos:end].replace("## Stage", "# Stage", 1).rstrip() + "\n")


def fingerprint(path):
    """Content fingerprint of a CSV: shape, columns and rounded values (file dates are ignored)."""
    d = pd.read_csv(path)
    num = d.select_dtypes("number").round(6)
    txt = d.select_dtypes(exclude="number").astype(str)
    h = hashlib.md5(pd.util.hash_pandas_object(pd.concat([num, txt], axis=1), index=False).values.tobytes()).hexdigest()
    return {"rows": len(d), "cols": list(d.columns), "hash": h}


def current():
    return {os.path.basename(p): fingerprint(p) for p in sorted(glob.glob("results/*.csv"))}


def freeze():
    json.dump(current(), open(MANIFEST, "w", encoding="utf-8"), indent=1)
    print(f"reference saved: {MANIFEST}")


def check():
    if not os.path.exists(MANIFEST):
        print("no reference yet; run with --freeze first"); return True
    ref, now = json.load(open(MANIFEST, encoding="utf-8")), current()
    ok = True
    for f, v in ref.items():
        if f not in now:
            print(f"  MISSING  {f}"); ok = False
        elif now[f]["hash"] != v["hash"]:
            print(f"  CHANGED  {f}  ({v['rows']} -> {now[f]['rows']} rows)"); ok = False
    for f in now:
        if f not in ref:
            print(f"  NEW      {f}")
    print("all earlier results unchanged" if ok else "some results changed: check before using them")
    return ok


def environment():
    os.makedirs("docs/logs", exist_ok=True)
    lines = [f"python=={platform.python_version()}"]
    for p in PACKAGES:
        try:
            lines.append(f"{p}=={metadata.version(p)}")
        except metadata.PackageNotFoundError:
            lines.append(f"# {p} not installed")
    open("docs/logs/environment.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("versions saved to docs/logs/environment.txt")


if __name__ == "__main__":
    if "--freeze" in sys.argv:
        freeze()
    elif "--check" in sys.argv:
        check()
    else:
        environment(); run_notebooks(); check()
