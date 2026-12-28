"""Radar 2: three models — Prime6 v2 (shipped), Google Gemma 4 E4B Mobile, Nvidia Nemotron 3.5 Bolt 4GB.
Every axis higher = better. Outer ring = best, inner = worst (per axis, min-max over the plotted finite values).
All three models are closed polygons. A spoke the model cannot run at all (OOM) is drawn at the centre
(marked X): that is not a value on the min-max scale and does not enter it.
Prime8 is not plotted: it joins this comparison once it enters RC stage.

Axis sources
  crit 1, 4, 5  Gemini Web Hydrogen (chars per contradiction, units not unsupported) and d3 coverage (`correct`),
                3-set macro mean over msdev / q12 / ali20 (43 meetings, 54 parts):
                RC2  -> reports/rc2/radar2_rc2_metrics.json
                others -> reports/v5_contr_hydroW/radar2_metrics.json
  crit 2        % units <= 2000 chars per 32k part, 3-set macro mean (formula of scripts/radar2_crit2.py):
                RC2 -> reports/rc2/radar2_rc2_metrics.json (per-meeting lengths recorded there)
                others -> recomputed from the runs/ directories
  crit 3, 6     RAM headroom = 3.5 - VmHWM (GB = MiB/1000, as in earlier A53 tables) and 4k cold prefill tok/s,
                all on one device, Galaxy A53 (SM_A5360, 8 GB, 4 threads): reports/rc2/radar2_a53_rc2_bolt.json.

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


def load(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as f:
        return json.load(f)


M = load("reports", "v5_contr_hydroW", "radar2_metrics.json")["arms"]
RC2 = load("reports", "rc2", "radar2_rc2_metrics.json")
E4B, BOLT = M["e4b mobile"], M["Bolt 4GB"]
A53 = load("reports", "rc2", "radar2_a53_rc2_bolt.json")["plotted"]
A53["Prime6 v2"] = A53.pop("Prime6 v2 RC2")  # the evidence file keeps the name used when it was measured
CAP = 3.5


def crit2(arm):  # computed from the runs (not hard-coded)
    pcts = []
    for ds in DS:
        ok, tot = arm_counts(DATA_ROOT, arm, ds)
        pcts.append(100.0 * ok / tot)
    return sum(pcts) / len(DS)


NAMES = ("Prime6 v2", "Google Gemma 4 E4B Mobile", "Nvidia Nemotron 3.5 Bolt 4GB")
COLORS = ("#2f6fdb", "#d98a2f", "#2a9d8f")


def headroom(name):
    mb = A53[name]["vmhwm_mb"]
    return None if mb is None else CAP - mb / 1000.0


QUAL = (RC2, E4B, BOLT)
AX = [  # (label, values in NAMES order, log scale?, decimals)
    ("標準 1 · 每次矛盾的字數", [q["chars_per_contr_mean3"] for q in QUAL], True, 0),
    ("標準 2 · 摘要 ≤ 2,000 字/段 的比例 %", [RC2["crit2_pct_mean3"], crit2("e4b mobile"), crit2("Bolt 4GB")], False, 1),
    ("標準 3 · 記憶體餘裕 GB\n（上限 3.5 GB，A53，4k 冷預填）", [headroom(n) for n in NAMES], False, 2),
    ("標準 4 · 非無依據單元 %", [100 - q["unsup_pct_mean3"] for q in QUAL], False, 2),
    ("標準 5 · 覆蓋率 d3", [q["d3_mean3"] for q in QUAL], False, 3),
    ("標準 6 · 預填速度 tok/s\n（A53，4k 冷預填）", [A53[n]["prefill_tok_s"] for n in NAMES], False, 1),
]
LO = 0.25
UNSUPPORTED_R = 0.0  # radius of a spoke the model cannot run (OOM): the centre, inside the "worst measured" ring
# per-model drawing metadata (index = NAMES order); line style + marker repeat the identity carried by colour
MODEL = [
    {"lw": 3.0, "fill": 0.18, "ls": "-", "marker": "o", "ms": 7, "z": 4,
     "legend": "Prime6 v2（現行出貨模型）"},
    {"lw": 1.8, "fill": 0.05, "ls": "--", "marker": "s", "ms": 7, "z": 3,
     "legend": "Google Gemma 4 E4B Mobile（原版；標準 3、6：A53 4k OOM，✕）"},
    {"lw": 1.8, "fill": 0.05, "ls": "-.", "marker": "D", "ms": 7, "z": 2,
     "legend": "Nvidia Nemotron 3.5 Bolt 4GB（標準 3、6：mfa_engine 量測）"},
]


def scale(v, lg):
    f = (lambda x: math.log(max(x, 0.05))) if lg else (lambda x: x)
    pts = [f(x) for x in v if x is not None]
    lo, hi = min(pts), max(pts)
    return [None if x is None else LO + (1 - LO) * (((f(x) - lo) / (hi - lo)) if hi > lo else 1.0) for x in v]


labels, rows = [], tuple([] for _ in NAMES)
for lab, v, lg, d in AX:
    labels.append(f"{lab} (越高越好)\n" + " / ".join("OOM" if x is None else f"{x:.{d}f}" for x in v))
    for i, r in enumerate(scale(v, lg)):
        rows[i].append(r)
n = len(AX)
ang = [2 * math.pi * i / n for i in range(n)]
ang1 = ang + ang[:1]
fig, ax = plt.subplots(figsize=(12, 11.5), subplot_kw={"polar": True})
ax.set_theta_offset(math.pi / 2)
ax.set_theta_direction(-1)
for name, r, c, m in zip(NAMES, rows, COLORS, MODEL):
    rr = [UNSUPPORTED_R if x is None else x for x in r]
    ax.plot(ang1, rr + rr[:1], color=c, lw=m["lw"], ls=m["ls"], label=m["legend"],
            marker=m["marker"], ms=m["ms"], zorder=m["z"])
    ax.fill(ang1, rr + rr[:1], color=c, alpha=m["fill"], zorder=1)
    gone = [a for a, x in zip(ang, r) if x is None]
    if gone:
        ax.plot(gone, [UNSUPPORTED_R] * len(gone), ls="none", marker="X", ms=13, color=c, mec="white",
                zorder=6, clip_on=False)
ax.set_xticks(ang)
ax.set_xticklabels(labels, fontsize=10)
ax.tick_params(axis="x", pad=44)
ax.set_ylim(0, 1.05)
ax.set_rlabel_position(30)
ax.set_yticks([LO, 1.0])
ax.set_yticklabels(["最差", "最佳"], fontsize=8, color="#666")
ax.grid(color="#ccc", lw=0.6)
ax.spines["polar"].set_visible(False)
ax.set_title("Radar 2：三模型比較，每軸皆越外越好\n（軸內尺度：最差→最佳；品質軸為三個開發集平均，Gemini Web Hydrogen 評審）\n"
             "軸標下方數值依序為：Prime6 v2 / Google Gemma 4 E4B Mobile / Nvidia Nemotron 3.5 Bolt 4GB",
             fontsize=11, pad=56)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.28), ncol=1, frameon=False, fontsize=10)
fig.text(0.5, 0.012,
         "註：標準 3、6 為同一台 Galaxy A53（SM_A5360，8 GB，4 執行緒）實測；Prime6 v2 以 mfa_host、Nvidia Nemotron 3.5 Bolt 4GB 以 mfa_engine 量測（非官方 LiteRT-LM 執行環境）。\n"
         "Google Gemma 4 E4B Mobile（stock LiteRT-LM）於 A53 的 4k 測試發生 OOM 重啟：標準 3、6 畫在圓心（✕，非量測值，不列入軸內尺度）。\n"
         "尺度為三模型間相對值，差距請看數值（標準 6 實際僅差約 7%）。Prime8 進入 RC 階段後才會加入本圖。",
         ha="center", fontsize=8.5, color="#444")
fig.subplots_adjust(top=0.79, bottom=0.22, left=0.22, right=0.78)
out = sys.argv[1]
fig.savefig(out, format="svg" if out.endswith(".svg") else None)
print("wrote", out)
for lab, v, _, d in AX:
    print(lab.split("\n")[0], "->", ["OOM" if x is None else round(x, max(d, 2)) for x in v])
