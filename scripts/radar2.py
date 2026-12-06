"""Radar 2: Prime6-3.5GB, Prime6-2GB, e4b mobile ft v2. Same style/axes as scripts/readme_radar.py; every axis higher = better.
crit 1/4 from reports/v5_contr_hydroW/radar2_metrics.json (Gemini Web judge, run scripts/radar2_metrics.py first);
crit 2, 3, 6 constants as in readme_radar.py; Prime6-2GB crit 2 = 53/54, d3 = 0.6145. Prime6-2GB crit 1/4 from the 67 Hydrogen lots (p62gb_judge).
crit 3/6 on the Galaxy Note 10+ (SM-N9750, 4 threads, 2026-12-05): VmHWM e4b mobile-v2 ~7.0 GB (LiteRT-LM, 4k), Prime6-3.5GB 3.33 GB (upper bound of 3.32-3.33),
Prime6-2GB 1.96 GB at 4k; 4k prefill 31.2 / 39.1 / 36.5 tok/s (2GB: midpoint of 36.4-36.6). All six axes measured.
Usage: python3 scripts/radar2.py docs/img/radar2.svg"""
import json, math, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["DejaVu Sans", "Droid Sans Fallback"]
M = json.load(open("reports/v5_contr_hydroW/radar2_metrics.json"))["arms"]
FT, P35, P2 = M["e4b mobile ft v2"], M["Prime6-3.5GB"], M["Prime6-2GB"]
CAP = 3.5
NAMES = ("e4b mobile ft v2", "Prime6-3.5GB", "Prime6-2GB")
COLORS = ("#8a8f98", "#2f6fdb", "#d6336c")
N = None
# per model order: ft v2, Prime6-3.5GB, Prime6-2GB (None = not measured)
AX = [
    ("標準 1 · 每次矛盾的字數", [FT["chars_per_contr_mean3"], P35["chars_per_contr_mean3"], P2["chars_per_contr_mean3"]], True),
    ("標準 2 · 摘要 ≤ 2,000 字/段 的比例 %", [(40.0 + 61.5 + 100.0) / 3, (90.0 + 100.0 + 95.0) / 3, 100 * 53 / 54], False),
    ("標準 3 · 記憶體餘裕 GB\n（上限 3.5 GB，Note 10+）", [CAP - 7.0, CAP - 3.33, CAP - 1.96], False),
    ("標準 4 · 有依據句 %", [100 - FT["unsup_pct_mean3"], 100 - P35["unsup_pct_mean3"], 100 - P2["unsup_pct_mean3"]], False),
    ("標準 5 · 覆蓋率 d3", [FT["d3_mean3"], P35["d3_mean3"], M["Prime6-2GB"]["d3_mean3"]], False),
    ("標準 6 · 預填速度 tok/s（4k，Note 10+）", [31.2, 39.1, 36.5], False),
]
LO = 0.25
def scale(v, lg):
    f = (lambda x: math.log(max(x, 0.05))) if lg else (lambda x: x)
    pts = [f(x) for x in v if x is not None]; lo, hi = min(pts), max(pts)
    return [None if x is None else LO + (1 - LO) * (((f(x) - lo) / (hi - lo)) if hi > lo else 1.0) for x in v]
labels, rows = [], tuple([] for _ in NAMES)
for lab, v, lg in AX:
    fmt = lambda x: "未測" if x is None else (f"{x:.2f}" if x < 20 or 90 <= x <= 100 else f"{x:.0f}")
    labels.append(f"{lab} (越高越好)\n" + " / ".join(fmt(x) for x in v))
    for i, r in enumerate(scale(v, lg)): rows[i].append(r)
n = len(AX); ang = [2 * math.pi * i / n for i in range(n)]; ang1 = ang + ang[:1]
fig, ax = plt.subplots(figsize=(11, 11.5), subplot_kw={"polar": True})
ax.set_theta_offset(math.pi / 2); ax.set_theta_direction(-1)
for name, r, c in zip(NAMES, rows, COLORS):
    if None not in r:
        ax.plot(ang1, r + r[:1], color=c, lw=3 if name == "Prime6-3.5GB" else 1.8, label=name, marker="o", ms=5)
        ax.fill(ang1, r + r[:1], color=c, alpha=0.18 if name == "Prime6-3.5GB" else 0.08)
    else:
        ax.plot([a for a, x in zip(ang, r) if x is not None], [x for x in r if x is not None], ls="none", color=c, marker="D", ms=9, label=name + "（僅標示已測軸）")
ax.set_xticks(ang); ax.set_xticklabels(labels, fontsize=9); ax.tick_params(axis="x", pad=30)
ax.set_ylim(0, 1.05); ax.set_yticks([LO, 1.0]); ax.set_yticklabels(["最差", "最佳"], fontsize=7, color="#888")
ax.grid(color="#ccc", lw=0.6); ax.spines["polar"].set_visible(False)
ax.set_title("Radar 2：Prime6-3.5GB、Prime6-2GB 與 e4b mobile ft v2：每軸皆越外越好\n（軸內尺度：最差→最佳；三個開發集平均，Gemini Web Hydrogen 評審）\n軸標下方數值依序為：e4b mobile ft v2 / Prime6-3.5GB / Prime6-2GB", fontsize=10, pad=34)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False, fontsize=9)
fig.subplots_adjust(top=0.80, bottom=0.17, left=0.14, right=0.86)
fig.savefig(sys.argv[1], format="svg" if sys.argv[1].endswith(".svg") else None); print("wrote", sys.argv[1])
