"""README radar 1: e4b mobile ft v2 (mobile-v2, latest E4B in Prime Minutes) vs Prime6-3.5GB (Goal 1, candidate D2_S12 .tflite).

One axis = the quantitative metric of one evaluation criterion (README table), each oriented
so that higher = better and scaled to the best of the two models (best = 1). 3-set means
(msdev, q12, ali20), official agy Hydrogen, same dev sets:
  crit 1 chars per contradiction (1000 / contradictions per 1000 chars)
  crit 2 % units <= 2000 chars w/o [time], no runaway (mobile-v2 43/43 meetings, v6 52/54 parts)
  crit 3 RAM headroom under the 3.5 GB cap, GB @4k (A53 VmHWM: mobile-v2 2.658, v6 3.391)
  crit 4 supported sentences % (100 - unsupported %)
  crit 5 d3 coverage
  crit 6 prefill tok/s @4k (A53, 4 threads: mobile-v2 35.0 on mfa_engine, v6 29.4 on mfa5)
Criterion 7 (architecture) is not quantitative and is omitted.

Usage: python3 scripts/readme_radar.py docs/img/radar_v6.svg
"""
import math
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Every metric is oriented so that higher = better; axis value = x / best (best = 1).
# crit 1: chars per contradiction = 1000 / (contradictions per 1000 chars)
# crit 3: RAM headroom under the 3.5 GB cap = 3.5 - peak GB
# crit 4: supported sentences % = 100 - unsupported %
CAP = 3.5
# 2026-12-04: one judge for all four models = Gemini 4 Hydrogen via Gemini Web (reports/v5_contr_hydroW), 43 meetings.
# Order: mobile-v2, E4B stock, Bolt 4GB, Prime6-3.5GB. crit 2 = meetings whose summary <= 2000 chars x number of 32k parts.
# crit 3/6 on A53 @4k: E4B stock = same E4B mobile .litertlm format as mobile-v2 (assumed equal); Bolt 4GB = fused engine (36.3 tok/s, 2.6 GB).
C1K = ((4.62, 3.55, 2.23), (4.07, 2.91, 2.76), (5.63, 2.79, 2.18), (3.51, 2.12, 2.44))
UNS = ((0.0, 0.4, 0.0), (0.3, 0.2, 0.3), (0.8, 0.9, 2.0), (0.2, 0.2, 0.1))
CR2 = ((40.0, 61.5, 100.0), (0.0, 15.4, 100.0), (100.0, 92.3, 100.0), (90.0, 100.0, 95.0))
COV = ((0.692, 0.744, 0.646), (0.602, 0.653, 0.604), (0.526, 0.619, 0.634), (0.677, 0.682, 0.735))
RAM = (2.658, 2.658, 2.6, 3.391)
PRE = (35.0, 35.0, 36.3, 29.4)
# Each axis: (label, per-model 3-set means, higher_is_better, log). Axis-local scale: worst model at the
# inner ring (0.25), best at the outer ring (1.0); log axes spread small relative gaps.
mean = lambda v: sum(v) / len(v)
AX = [
    ("crit 1 · chars per contradiction", [1000 / mean(c) for c in C1K], True, True),
    ("crit 2 · % summaries ≤ 2000 chars/part", [mean(c) for c in CR2], True, False),
    ("crit 3 · RAM headroom GB\n(3.5 GB cap, @4k, A53)", [CAP - r for r in RAM], True, False),
    ("crit 4 · supported sentences %", [100 - mean(u) for u in UNS], True, False),
    ("crit 5 · coverage d3", [mean(c) for c in COV], True, False),
    ("crit 6 · prefill tok/s @4k (A53)", list(PRE), True, False),
]
NAMES = ("mobile-v2 (e4b mobile ft v2)", "Gemma 4 E4B mobile (stock)", "Bolt 4GB (base)", "Prime6-3.5GB (Goal 1)")
COLORS = ("#8a8f98", "#d98a2f", "#3fa27a", "#2f6fdb")
LO = 0.25

def scale(v, hib, lg):
    f = (lambda x: math.log(max(x, 0.05))) if lg else (lambda x: x)
    lo, hi = min(map(f, v)), max(map(f, v))
    out = [(f(x) - lo) / (hi - lo) if hi > lo else 1.0 for x in v]
    return [LO + (1 - LO) * (t if hib else 1 - t) for t in out]

labels, rows = [], tuple([] for _ in NAMES)
for lab, v, hib, lg in AX:
    tag = ("log, " if lg else "") + ("higher = better" if hib else "lower = better")
    fmt = lambda x: f"{x:.2f}" if 90 <= x <= 100 else (f"{x:.0f}" if x >= 20 else f"{x:.2f}")
    labels.append(f"{lab} ({tag})\n" + " / ".join(fmt(x) for x in v))
    for i, r in enumerate(scale(v, hib, lg)):
        rows[i].append(r)

n = len(AX)
ang = [2 * math.pi * i / n for i in range(n)]
ang += ang[:1]
fig, ax = plt.subplots(figsize=(11, 11.5), subplot_kw={"polar": True})
ax.set_theta_offset(math.pi / 2)
ax.set_theta_direction(-1)
for name, r, c in zip(NAMES, rows, COLORS):
    lw = 3 if name.startswith("Prime6") else 1.8
    ax.plot(ang, r + r[:1], color=c, lw=lw, label=name, marker="o", ms=5)
    ax.fill(ang, r + r[:1], color=c, alpha=0.08 if not name.startswith("Prime6") else 0.18)
ax.set_xticks(ang[:-1])
ax.set_xticklabels(labels, fontsize=9)
ax.tick_params(axis="x", pad=30)
ax.set_ylim(0, 1.05)
ax.set_yticks([LO, 1.0])
ax.set_yticklabels(["worst", "best"], fontsize=7, color="#888")
ax.grid(color="#ccc", lw=0.6)
ax.spines["polar"].set_visible(False)
ax.set_title("Prime6-3.5GB vs baselines — outer = better on every axis\n(axis-local scale: worst→best; log scale on crit 1; 3-set mean, Gemini Hydrogen judge, 43 meetings)\nvalues under each axis: mobile-v2 / E4B stock / Bolt 4GB / Prime6-3.5GB",
             fontsize=10, pad=34)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False, fontsize=9)
fig.subplots_adjust(top=0.80, bottom=0.17, left=0.14, right=0.86)
fig.savefig(sys.argv[1], format="svg" if sys.argv[1].endswith(".svg") else None)
print("wrote", sys.argv[1])
