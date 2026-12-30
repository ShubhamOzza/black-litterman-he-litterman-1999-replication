"""Read the bar heights of the paper's twelve charts out of the PDF and write paper/chart_values.json.

The Goldman Sachs PDF draws every chart as vector graphics: each bar is a filled rectangle and each axis tick is a
text label. So the bars can be measured instead of eyeballed. For each chart I take the axis tick labels, fit the
straight line that maps a label's position on the page to its value, find the baseline (the edge most bars share)
and convert the far edge of every bar into a value. Bars are matched to countries (or cases, in Chart 4) by the
position of the category labels, and to series by fill colour in legend order. A bar that is not drawn has height
zero.

The PDF is not in the repo (Goldman Sachs copyright). Put a copy at paper/he_litterman_1999.pdf; the URL is in
config.yaml under paper.pdf_url.

    python tools/digitize_charts.py
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "paper" / "he_litterman_1999.pdf"
OUT = ROOT / "paper" / "chart_values.json"

COUNTRIES = ["AUL", "CAN", "FRA", "GER", "JAP", "UKG", "USA"]
CASES = {"Example": "example_3", "More": "more_bullish_canada", "Less": "less_confident_germany"}
FILLS = [(0.24, 0.05, 0.48), (0.87, 0.0, 0.14), (0.0, 0.62, 0.24)]      # legend order: first, second, third series
NUMBER = re.compile(r"^-?\d+(\.\d+)?%?$")

# chart: (pdf page = printed page number, largest tick on its value axis, series names in legend order)
CHARTS = {
    "chart1a": (3, 1.00, ["equal_returns", "shifted_for_europe"]),
    "chart1b": (4, 0.12, ["equilibrium_returns", "shifted_returns"]),
    "chart1c": (5, 0.80, ["equilibrium_weights", "shifted_weights"]),
    "chart2a": (7, 0.12, ["equilibrium_returns", "bl_returns"]),
    "chart2b": (8, 0.80, ["equilibrium_weights", "optimal_weights"]),
    "chart2c": (8, 0.50, ["deviation"]),
    "chart3a": (9, 1.50, ["view_germany", "view_canada", "deviation"]),
    "chart3b": (9, 0.75, ["equilibrium_weights", "optimal_weights"]),
    "chart4": (10, 0.60, ["lambda_germany", "lambda_canada"]),
    "chart5": (11, 0.75, ["equilibrium_weights", "constrained_weights", "deviation"]),
    "chart6": (12, 0.75, ["equilibrium_weights", "constrained_weights", "deviation"]),
    "chart7": (13, 0.75, ["equilibrium_weights", "constrained_weights", "deviation"]),
}


def tick_value(s: str) -> float:
    return float(s.rstrip("%")) / (100 if s.endswith("%") else 1)


def axes_on(page) -> list[dict]:
    """Every value axis on the page: tick labels aligned on one edge (right edge, or left edge on a rotated page)."""
    words = [w for w in page.get_text("words") if NUMBER.match(w[4])]
    edge = 2 if page.rotation == 0 else 0
    groups: list[list] = []
    for w in sorted(words, key=lambda w: w[edge]):
        if groups and abs(groups[-1][0][edge] - w[edge]) < 1.5:
            groups[-1].append(w)
        else:
            groups.append([w])
    axes = []
    for g in groups:
        g.sort(key=lambda w: (w[1] + w[3]) / 2)
        run = [g[0]]
        for w in g[1:] + [None]:
            if w is not None and (w[1] + w[3]) / 2 - (run[-1][1] + run[-1][3]) / 2 < 40:
                run.append(w)
                continue
            if len(run) >= 4:
                y = np.array([(r[1] + r[3]) / 2 for r in run])
                v = np.array([tick_value(r[4]) for r in run])
                slope, icpt = np.polyfit(y, v, 1)
                axes.append({"ticks": v, "y": y, "slope": slope, "resid": float(np.abs(icpt + slope * y - v).max())})
            run = [w] if w is not None else []
    return axes


def categories_on(page, chart: str) -> dict[str, float]:
    words = page.get_text("words")
    names = CASES if chart == "chart4" else {c: c for c in COUNTRIES}
    found = {}
    for w in words:
        if w[4] in names and names[w[4]] not in found:
            found[names[w[4]]] = (w[0] + w[2]) / 2
    return found


def read_chart(doc, chart: str) -> dict:
    page_no, top, series = CHARTS[chart]
    page = doc[page_no]
    axis = next(a for a in axes_on(page) if np.isclose(a["ticks"].max(), top))
    lo, hi = axis["y"].min() - 15, axis["y"].max() + 15
    W, H = page.rect.width, page.rect.height
    bars = []
    for d in page.get_drawings():
        f, r = d.get("fill"), d["rect"]
        if not f or r.x0 < 0 or r.y0 < 0 or r.x1 > W or r.y1 > H or r.width <= 3 or r.y0 < lo or r.y1 > hi:
            continue
        fill = tuple(round(c, 2) for c in f)
        if fill in FILLS:
            bars.append((fill, r))
    edges = [round(e, 1) for _, r in bars for e in (r.y0, r.y1)]
    base = max(set(edges), key=edges.count)
    cats = categories_on(page, chart)
    out = {s: {c: 0.0 for c in cats} for s in series}
    for fill, r in bars:
        far = r.y1 if abs(r.y0 - base) < abs(r.y1 - base) else r.y0
        cat = min(cats, key=lambda c: abs(cats[c] - (r.x0 + r.x1) / 2))
        out[series[FILLS.index(fill)]][cat] = round(float(axis["slope"] * (far - base)), 5)
    return {"page": page_no, "axis_fit_max_error": round(axis["resid"], 5), "values": out}


if __name__ == "__main__":
    doc = pymupdf.open(PDF)
    res = {"_about": ("Bar heights measured from the vector drawings of the paper's charts by tools/digitize_charts.py. "
                      "Values are fractions (0.05 = 5%); Chart 4 values are the view weights lambda. "
                      "axis_fit_max_error is the largest gap between a tick label and the fitted axis line, "
                      "a floor on the precision of the reading."),
           "source": "He and Litterman (1999), PDF pages 3-13 (pages are the printed page numbers)"}
    for chart in CHARTS:
        res[chart] = read_chart(doc, chart)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(OUT.relative_to(ROOT))
