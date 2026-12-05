"""Radar chart for the README: mobile-v2 (published in Prime Minutes) vs v6 D2_S12 .tflite.

Only metrics measured on both models under the same judge are plotted:
d3 coverage (higher = better) and Hydrogen contradictions per 1000 chars
(plotted inverted, so outer = fewer contradictions). Each axis is scaled to the
best of the two models (best = 1.0); raw values are printed on the labels.
Memory/speed are omitted: mobile-v2 was measured on a Reno7 at 4k, v6 on an A53 at 32k.

Usage: python3 scripts/readme_radar.py docs/img/radar_v6.svg
"""
import math
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SETS = ("msdev", "q12", "ali20")
# README table (official agy Hydrogen, 43 meetings, CPU LiteRT for v6)
DATA = {  # Gemini 4 Hydrogen via Gemini Web (reports/v5_contr_hydroW), 43 meetings, 2026-12-04
    "mobile-v2 (Prime Minutes)": {"cov": (0.692, 0.744, 0.646), "c1k": (4.62, 3.55, 2.23)},
    "Gemma 4 E4B stock": {"cov": (0.602, 0.653, 0.604), "c1k": (4.07, 2.91, 2.76)},
    "Bolt 4GB (base)": {"cov": (0.526, 0.619, 0.634), "c1k": (5.63, 2.79, 2.18)},
    "Prime6-3.5GB .litertlm": {"cov": (0.677, 0.682, 0.735), "c1k": (3.51, 2.12, 2.44)},
}
COLORS = ("#8a8f98", "#d98a2f", "#3fa27a", "#2f6fdb")

axes, rows = [], {k: [] for k in DATA}
for i, s in enumerate(SETS):
    vals = {k: v["cov"][i] for k, v in DATA.items()}
    best = max(vals.values())
    axes.append(f"coverage d3 · {s}\n" + " / ".join(f"{x:.3f}" for x in vals.values()))
    for k, x in vals.items():
        rows[k].append(x / best)
for i, s in enumerate(SETS):
    vals = {k: v["c1k"][i] for k, v in DATA.items()}
    best = min(vals.values())
    axes.append(f"fewer contradictions · {s}\n(per 1000 ch) " + " / ".join(f"{x:.2f}" for x in vals.values()))
    for k, x in vals.items():
        rows[k].append(best / x)

n = len(axes)
ang = [2 * math.pi * i / n for i in range(n)] + [0]
fig, ax = plt.subplots(figsize=(8, 7), subplot_kw={"polar": True})
for (name, r), c in zip(rows.items(), COLORS):
    ax.plot(ang, r + r[:1], color=c, lw=2, label=name)
    ax.fill(ang, r + r[:1], color=c, alpha=0.15)
ax.set_xticks(ang[:-1])
ax.set_xticklabels(axes, fontsize=8)
ax.tick_params(axis="x", pad=14)
ax.set_rlabel_position(100)
ax.set_ylim(0.3, 1.02)
ax.set_yticks([0.4, 0.6, 0.8, 1.0])
ax.set_yticklabels(["0.4", "0.6", "0.8", "best"], fontsize=7, color="#666")
ax.set_title("Outer = better (axis scaled to best model); labels in legend order", fontsize=9, pad=24)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False)
fig.tight_layout()
fig.savefig(sys.argv[1], format="svg" if sys.argv[1].endswith(".svg") else None)
print("wrote", sys.argv[1])
