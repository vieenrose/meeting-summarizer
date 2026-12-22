"""Radar 2: five models — Prime6-3.5GB, Prime6-2GB, Prime4, e4b mobile (original Gemma-4 E4B), Nvidia Nemotron 3.5 Bolt 4GB.
Every axis higher = better. Outer ring = best, inner = worst (per axis, min-max over measured values).
All five models are closed polygons. A spoke the model cannot run at all (OOM) is drawn at the centre
(marked X): that is not a value on the min-max scale and does not enter it.

Axis sources
  crit 1  chars per contradiction: reports/v5_contr_hydroW/radar2_metrics.json (Gemini Web Hydrogen, 3-set mean).
  crit 2  % units <= 2000 chars per 32k part: scripts/radar2_crit2.py (formula reproduced bit-for-bit on the runs/ directories).
  crit 3  RAM headroom under the 3.5 GB cap = 3.5 - VmHWM GB @4k cold, Galaxy A53 (SM_A5360, 8 GB, 4 threads), results_a53_5models.json.
          Prime4 (mfa_engine e4b_fused_m65537.tflite): VmHWM 2.598 GB. Prime6-3.5GB 3.234 GB, Prime6-2GB 1.913 GB.
          Nvidia Nemotron 3.5 Bolt 4GB (mfa_engine bolt_fused_m65537.tflite, same runtime as Prime4): VmHWM 2.598 GB.
          e4b mobile (original, stock LiteRT-LM gemma-4-E4B-it.litertlm): OOM reboot at 4k -> None (unsupported).
  crit 4  supported sentences % = 100 - unsupported %, reports/v5_contr_hydroW/radar2_metrics.json.
  crit 5  d3 coverage, 3-set mean, reports/v5_contr_hydroW/radar2_metrics.json.
  crit 6  prefill tok/s @4k cold, Galaxy A53: Prime4 (mfa_engine) 27.3, Prime6-3.5GB 18.6, Prime6-2GB 30.4.
          Nvidia Nemotron 3.5 Bolt 4GB (mfa_engine, 3,599 tokens) 27.2; its official stock graph is capped at
          2048 tokens (866-token run, not plotted). e4b (original) OOM at 4k -> None (unsupported).

Usage: RADAR_DATA_ROOT=/path/with/runs_and_data python3 scripts/radar2.py docs/img/radar2.svg
"""
import json, math, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from radar2_crit2 import DS, arm_counts  # noqa: E402

plt.rcParams["font.family"] = ["DejaVu Sans", "Droid Sans Fallback"]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.environ.get("RADAR_DATA_ROOT", ROOT)  # dir holding runs/ and data/ (untracked in git)
M = json.load(open(os.path.join(ROOT, "reports/v5_contr_hydroW/radar2_metrics.json")))["arms"]
FT, E4B, BOLT, P35, P2 = (M[k] for k in ("e4b mobile ft v2", "e4b mobile", "Bolt 4GB", "Prime6-3.5GB", "Prime6-2GB"))
CAP = 3.5
# crit 2 computed from the runs (not hard-coded)
def crit2(arm):
    pcts, pooled = [], [0, 0]
    for ds in DS:
        ok, tot = arm_counts(DATA_ROOT, arm, ds)
        pcts.append(100.0 * ok / tot)
        pooled[0] += ok; pooled[1] += tot
    return sum(pcts) / 3, pooled
C2 = {a: crit2(a) for a in ("e4b mobile ft v2", "e4b mobile", "Bolt 4GB", "Prime6-3.5GB")}
_p = [0, 0]
for _ds in DS:
    _ok, _tot = arm_counts(DATA_ROOT, "Prime6-2GB", _ds); _p[0] += _ok; _p[1] += _tot
C2_P2 = 100.0 * _p[0] / _p[1]  # Prime6-2GB per-part, pooled (53/54)

NAMES = ("Prime4", "Google Gemma 4 E4B Mobile（原版）", "Nvidia Nemotron 3.5 Bolt 4GB", "Prime6-3.5GB", "Prime6-2GB")
COLORS = ("#6c757d", "#d98a2f", "#2a9d8f", "#2f6fdb", "#d6336c")
# per model order: ft v2, e4b original, Nvidia Nemotron 3.5 Bolt 4GB, Prime6-3.5GB, Prime6-2GB  (None = cannot run the 4k test)
AX = [
    ("標準 1 · 每次矛盾的字數", [FT["chars_per_contr_mean3"], E4B["chars_per_contr_mean3"], BOLT["chars_per_contr_mean3"], P35["chars_per_contr_mean3"], P2["chars_per_contr_mean3"]], True),
    ("標準 2 · 摘要 ≤ 2,000 字/段 的比例 %", [C2["e4b mobile ft v2"][0], C2["e4b mobile"][0], C2["Bolt 4GB"][0], C2["Prime6-3.5GB"][0], C2_P2], False),
    ("標準 3 · 記憶體餘裕 GB\n（上限 3.5 GB，Galaxy A53，4k 冷預填）", [CAP - 2.598, None, CAP - 2.598, CAP - 3.234, CAP - 1.913], False),
    ("標準 4 · 有依據句 %", [100 - FT["unsup_pct_mean3"], 100 - E4B["unsup_pct_mean3"], 100 - BOLT["unsup_pct_mean3"], 100 - P35["unsup_pct_mean3"], 100 - P2["unsup_pct_mean3"]], False),
    ("標準 5 · 覆蓋率 d3", [FT["d3_mean3"], E4B["d3_mean3"], BOLT["d3_mean3"], P35["d3_mean3"], P2["d3_mean3"]], False),
    ("標準 6 · 預填速度 tok/s（4k，Galaxy A53）", [27.3, None, 27.2, 18.6, 30.4], False),
]
LO = 0.25
UNSUPPORTED_R = 0.0  # radius of a spoke the model cannot run (OOM): the centre, inside the "worst measured" ring
# per-model drawing metadata (index = NAMES order)
MODEL = [
    {"lw": 1.8, "fill": 0.06, "ls": "-",  "marker": "o", "ms": 5},                                  # Prime4
    {"lw": 1.8, "fill": 0.05, "ls": "--", "marker": "s", "ms": 7,                                   # Gemma 4 E4B 原版
     "legend_suffix": "（標準 3、6：8 GB A53 4k OOM 重啟，畫在圓心 ✕）"},
    {"lw": 1.8, "fill": 0.05, "ls": "-.", "marker": "D", "ms": 7,                                   # Bolt 4GB
     "legend_suffix": "（標準 3、6：mfa_engine 量測）"},
    {"lw": 3,   "fill": 0.16, "ls": "-",  "marker": "o", "ms": 5},                                  # Prime6-3.5GB
    {"lw": 2.2, "fill": 0.10, "ls": "-",  "marker": "o", "ms": 5},                                  # Prime6-2GB
]
def scale(v, lg):
    f = (lambda x: math.log(max(x, 0.05))) if lg else (lambda x: x)
    pts = [f(x) for x in v if x is not None]; lo, hi = min(pts), max(pts)
    return [None if x is None else LO + (1 - LO) * (((f(x) - lo) / (hi - lo)) if hi > lo else 1.0) for x in v]
labels, rows = [], tuple([] for _ in NAMES)
DEC = [0, 1, 2, 2, 3, 1]  # decimals per axis: 0 chars/contr, 1 crit2, 2 RAM, 2 supported, 3 d3, 1 prefill
for lab, v, lg in AX:
    d = DEC[len(labels)]
    labels.append(f"{lab} (越高越好)\n" + " / ".join("OOM" if x is None else f"{x:.{d}f}" for x in v))
    for i, r in enumerate(scale(v, lg)): rows[i].append(r)
n = len(AX); ang = [2 * math.pi * i / n for i in range(n)]; ang1 = ang + ang[:1]
fig, ax = plt.subplots(figsize=(12.5, 11.5), subplot_kw={"polar": True})
ax.set_theta_offset(math.pi / 2); ax.set_theta_direction(-1)
for i, (name, r, c) in enumerate(zip(NAMES, rows, COLORS)):
    m = MODEL[i]
    rr = [UNSUPPORTED_R if x is None else x for x in r]
    ax.plot(ang1, rr + rr[:1], color=c, lw=m["lw"], ls=m["ls"], label=name + m.get("legend_suffix", ""),
            marker=m["marker"], ms=m["ms"])
    ax.fill(ang1, rr + rr[:1], color=c, alpha=m["fill"])
    gone = [a for a, x in zip(ang, r) if x is None]
    if gone:
        ax.plot(gone, [UNSUPPORTED_R] * len(gone), ls="none", marker="X", ms=12, color=c, mec="white", zorder=5)
ax.set_xticks(ang); ax.set_xticklabels(labels, fontsize=9); ax.tick_params(axis="x", pad=48)
ax.set_ylim(0, 1.05); ax.set_yticks([LO, 1.0]); ax.set_yticklabels(["最差", "最佳"], fontsize=7, color="#888")
ax.grid(color="#ccc", lw=0.6); ax.spines["polar"].set_visible(False)
ax.set_title("Radar 2：五模型比較，每軸皆越外越好\n（軸內尺度：最差→最佳；三個開發集平均，Gemini Web Hydrogen 評審）\n軸標下方數值依序為：Prime4 / Google Gemma 4 E4B Mobile（原版） / Nvidia Nemotron 3.5 Bolt 4GB / Prime6-3.5GB / Prime6-2GB", fontsize=10, pad=34)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.27), ncol=2, frameon=False, fontsize=9)
fig.text(0.5, 0.02, "註：標準 3、6 為 Galaxy A53（SM_A5360，8 GB，4 執行緒）實測。Prime4 與 Nvidia Nemotron 3.5 Bolt 4GB 以 mfa_engine 量測（非官方 LiteRT-LM 執行環境）；"
         "後者官方圖形上限 2048 tokens。\n"
         "Google Gemma 4 E4B 原版（stock LiteRT-LM）於 A53 的 4k 測試發生 OOM 重啟：標準 3、6 無法執行，畫在圓心（✕，非量測值，不列入軸內尺度）。",
         ha="center", fontsize=8, color="#555")
fig.subplots_adjust(top=0.80, bottom=0.20, left=0.20, right=0.80)
out = sys.argv[1]
fig.savefig(out, format="svg" if out.endswith(".svg") else None); print("wrote", out)
print("crit2:", {k: round(v[0], 2) for k, v in C2.items()}, "P2", round(C2_P2, 2))
