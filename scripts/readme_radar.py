"""README radar 1: e4b mobile ft v2 (mobile-v2, latest E4B in Prime Minutes) vs v6 Goal 1 D2_S12 .tflite.

One axis = the quantitative metric of one evaluation criterion (README table),
3-set mean (msdev, q12, ali20), official agy Hydrogen, same dev sets:
  crit 1 contradictions per 1000 chars (lower = better, plotted best/x)
  crit 4 unsupported-sentence rate %   (lower = better, plotted best/x)
  crit 5 d3 coverage                   (higher = better, plotted x/best)
  crit 2 readability: % units <= 2000 chars w/o [time], no runaway (higher = better;
         mobile-v2 app prose 43/43 meetings, v6 52/54 parts)
  crit 3 peak RAM GB @4k (lower = better; A53 VmHWM: mobile-v2 2.658, v6 3.391)
  crit 6 prefill tok/s @4k (higher = better; A53, 4 threads: mobile-v2 35.0, v6 29.4)
Criteria 3 and 6: same phone (Galaxy A53); mobile-v2 on mfa_engine, v6 on mfa5.
Criterion 7 (architecture) is not quantitative and is omitted.

Usage: python3 scripts/readme_radar.py docs/img/radar_v6.svg
"""
import math
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# (label, higher_is_better, mobile-v2 per set, v6 per set)
CRIT = [
    ("crit 1 · contradictions / 1000 chars", False, (6.35, 4.69, 3.59), (4.63, 2.89, 3.16)),
    ("crit 2 · readability % ≤ 2000 chars", True, (100.0,), (96.3,)),
    ("crit 3 · peak RAM GB @4k", False, (2.658,), (3.391,)),
    ("crit 4 · unsupported sentences %", False, (0.0, 0.37, 0.0), (0.0, 0.34, 0.25)),
    ("crit 5 · coverage d3", True, (0.692, 0.744, 0.646), (0.6742, 0.6780, 0.7226)),
    ("crit 6 · prefill tok/s @4k", True, (35.0,), (29.4,)),
]
NAMES = ("e4b mobile ft v2 (mobile-v2, Prime Minutes)", "v6 Goal 1 D2_S12 .tflite")
COLORS = ("#8a8f98", "#2f6fdb")

labels, rows = [], ([], [])
for lab, hib, *vals in CRIT:
    m = [sum(v) / len(v) for v in vals]
    best = max(m) if hib else min(m)
    labels.append(f"{lab}\n{m[0]:.3g} / {m[1]:.3g}")
    for i, x in enumerate(m):
        rows[i].append(x / best if hib else best / x)

n = len(labels)
ang = [2 * math.pi * i / n for i in range(n)]
ang += ang[:1]
fig, ax = plt.subplots(figsize=(8, 7.5), subplot_kw={"polar": True})
ax.set_theta_offset(math.pi / 2)
ax.set_theta_direction(-1)
for name, r, c in zip(NAMES, rows, COLORS):
    ax.plot(ang, r + r[:1], color=c, lw=2, label=name)
    ax.fill(ang, r + r[:1], color=c, alpha=0.15)
ax.set_xticks(ang[:-1])
ax.set_xticklabels(labels, fontsize=9)
ax.tick_params(axis="x", pad=18)
ax.set_rlabel_position(0)
ax.set_ylim(0.3, 1.02)
ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
ax.set_yticklabels(["0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "best"], fontsize=7, color="#666")
ax.set_title("One axis per criterion (3-set mean); outer = better; labels: mobile-v2 / v6", fontsize=9, pad=28)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
fig.subplots_adjust(top=0.85, bottom=0.15)
fig.savefig(sys.argv[1], format="svg" if sys.argv[1].endswith(".svg") else None)
print("wrote", sys.argv[1])
