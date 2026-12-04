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
C1K = ((6.35, 4.69, 3.59), (4.63, 2.89, 3.16))
UNS = ((0.0, 0.37, 0.0), (0.0, 0.34, 0.25))
RAM = (2.658, 3.391)
CRIT = [
    ("crit 1 · chars per contradiction", tuple(1000 / x for x in C1K[0]), tuple(1000 / x for x in C1K[1])),
    ("crit 2 · % parts ≤ 2000 chars", (100.0,), (96.3,)),
    ("crit 3 · RAM headroom under 3.5 GB", (CAP - RAM[0],), (CAP - RAM[1],)),
    ("crit 4 · supported sentences %", tuple(100 - x for x in UNS[0]), tuple(100 - x for x in UNS[1])),
    ("crit 5 · coverage d3", (0.692, 0.744, 0.646), (0.6742, 0.6780, 0.7226)),
    ("crit 6 · prefill tok/s @4k", (35.0,), (29.4,)),
]
NAMES = ("e4b mobile ft v2 (mobile-v2, Prime Minutes)", "Prime6-3.5GB (Goal 1)")
COLORS = ("#8a8f98", "#2f6fdb")

labels, rows = [], ([], [])
for lab, *vals in CRIT:
    m = [sum(v) / len(v) for v in vals]
    best = max(m)
    labels.append(f"{lab}\n{m[0]:.3g} / {m[1]:.3g}")
    for i, x in enumerate(m):
        rows[i].append(x / best)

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
ax.tick_params(axis="x", pad=28)
ax.set_rlabel_position(0)
ax.set_ylim(0, 1.02)
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "best"], fontsize=7, color="#666")
ax.set_title("Every metric: higher = better (3-set mean, scaled to best); labels: mobile-v2 / Prime6-3.5GB", fontsize=9, pad=28)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
fig.subplots_adjust(top=0.85, bottom=0.15)
fig.savefig(sys.argv[1], format="svg" if sys.argv[1].endswith(".svg") else None)
print("wrote", sys.argv[1])
