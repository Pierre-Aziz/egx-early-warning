"""Build the stand-alone dashboard page from the exported result files.
Run from the repository root:  python src/build_dashboard.py
Reads  dashboard/*.csv and dashboard/source/ ; writes dashboard/index.html, which opens in any browser without a server.
The page only displays results. No model is fitted here."""
import json
from pathlib import Path

DASH = Path(__file__).resolve().parents[1] / "dashboard"
SRC = DASH / "source"
TABLES = ["firms", "history", "economy", "pooled", "tiers_test", "importance", "decisions", "validation",
          "year_summary", "rate_scores", "inflation_base"]


def read(path):
    return path.read_text(encoding="utf-8")


data = json.dumps({t: read(DASH / f"{t}.csv") for t in TABLES}).replace("</", "<\\/")
page = read(SRC / "page.html").replace('<link rel="stylesheet" href="fonts.css">', f"<style>{read(SRC / 'fonts.css')}</style>")
html = ("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width\"><meta name=\"robots\" content=\"noindex\">"
        "<title>EGX early-warning dashboard</title><style>body{margin:0}</style></head><body>"
        f"<script>{read(SRC / 'd3.min.js')}</script><script>window.__RAW={data}</script><script>{read(SRC / 'runtime.js')}</script>"
        f"<div id=\"dash-root\">{page}</div><script>__go()</script></body></html>")
(DASH / "index.html").write_text(html, encoding="utf-8")
print(f"dashboard/index.html written ({len(html) // 1024} KB)")
