"""Write reports/card.json, the portfolio card, from results.json.

The text comes from tokens and the thumbnail is drawn from the measured and replicated Chart 3B weights, so the card
carries no typed number.

    python tools/make_card.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

DESC = ("Rebuilt He and Litterman's seven-market example from its two tables and measured all "
        "{{results.prose.bars_n}} bars of its twelve charts from the PDF. {{results.prose.claims_held}} of "
        "{{results.prose.claims_n}} claims hold: the unconstrained portfolio is the market plus the views to "
        "{{results.prose.exact_max:.0e}}, and the measured charts corrected two of my earlier readings. On seven "
        "country ETFs since 2001 a momentum view had no edge, and the blend's Sharpe ratio of "
        "{{results.backtest.stats.bl_momentum.sharpe:.2f}} trailed the market's "
        "{{results.backtest.stats.market_cap.sharpe:.2f}} (p = {{results.backtest.sharpe_tests.bl_momentum.p:.2f}}).")


def thumb(res: dict) -> str:
    names = res["paper"]["countries"]
    rep = res["paper"]["replicated"]["chart3b"]
    meas = res["paper"]["measured"]["chart3b"]
    vals = [v for s in rep.values() for v in s.values()]
    lo, hi = min(vals + [0.0]), max(vals)
    y = lambda v: 140 - (v - lo) / (hi - lo) * 110  # noqa: E731
    out = ['<svg viewBox="0 0 320 160" preserveAspectRatio="none">',
           '<text x="160" y="16" font-family="IBM Plex Mono,monospace" font-size="8.5" fill="rgba(20,30,20,.45)" '
           'text-anchor="middle">MARKET WEIGHTS vs TWO-VIEW BL WEIGHTS</text>',
           f'<line x1="14" y1="{y(0):.1f}" x2="306" y2="{y(0):.1f}" stroke="#9aa5b1" stroke-width="0.8"/>']
    for i, c in enumerate(names):
        x0 = 22 + i * 41
        for j, (s, col) in enumerate((("equilibrium_weights", "#9aa5b1"), ("optimal_weights", "#1F5C3E"))):
            v = rep[s][c]
            top, bot = sorted((y(v), y(0)))
            out.append(f'<rect x="{x0 + j * 15}" y="{top:.1f}" width="13" height="{max(bot - top, 0.8):.1f}" fill="{col}"/>')
        out.append(f'<circle cx="{x0 + 21.5}" cy="{y(meas["optimal_weights"][c]):.1f}" r="2.6" fill="none" '
                   'stroke="#B5432F" stroke-width="1.2"/>')
    out.append("</svg>")
    return "".join(out)


if __name__ == "__main__":
    ctx = load_context(ROOT)
    card = {"tag": "Replication",
            "title": "Is a Black-Litterman Portfolio Just the Market Plus Your Views? Replicating He & Litterman (1999)",
            "desc": render_text(DESC, ctx),
            "stack": ["Python", "NumPy", "SciPy", "PyMuPDF", "Black-Litterman"],
            "page": "projects/black-litterman-he-litterman-1999-replication.html",
            "thumb": thumb(ctx["results"])}
    out = ROOT / "reports" / "card.json"
    out.write_text(json.dumps(card, indent=1, ensure_ascii=False), encoding="utf-8")
    print(out.relative_to(ROOT))
