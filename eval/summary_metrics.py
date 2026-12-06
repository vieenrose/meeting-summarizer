"""Summary quality and efficiency metrics from a judge_prose.py --units report (no extra judge calls).

Per session, then averaged:
  recall        gold points conveyed (on the recoverable points when --rec is given: moneyshow human gold)
  exact         points conveyed with their details right (figures, names, owners), not just the topic
  recall@B      points conveyed within the first B characters of the summary (length-fair comparison:
                a longer list cannot win by length alone)
  pts/100c      conveyed points per 100 characters (information density)
  repeats       share of units that only restate an earlier unit of the same block (paragraph or list)
  worst third   recall in the weakest third of the meeting (gold points located by their own timestamp,
                or by distill/ms_gold_recoverable.py --locate 3 for gold without one)
  simp/1k       simplified-Chinese characters per 1000 (the target is zh-TW)
Efficiency (--journals: reading tokens; --convert: conversion tokens, distill/convert_targets.py "usage"):
  tokens per meeting hour (prefill / decode, reading + conversion), phone minutes of conversion at --phone-pp/--phone-tg
  (all conversion calls counted after the end: an upper bound when stage 1 runs online), points per phone minute.

usage: summary_metrics.py --report reports/judge_prose_X.json [--rec runs/v2/ms-gold-rec-dev | --gold runs/v2/w4000]
         [--journals runs/student/J] [--convert runs/convert/X] [--budgets 500,1000,1500]
"""
import argparse
import json
import os
import re
import statistics

import opencc

CITE = re.compile(r"\[(\d+:\d{2}(?::\d{2})?)\]")
_S2T = opencc.OpenCC("s2tw")   # Taiwan forms: s2t would flag 群, 峰 (it prefers 羣, 峯)
TW_OK = set("台")      # s2t turns these into another form, but they are standard in Taiwan


def sec(ts):
    p = [int(x) for x in ts.split(":")]
    return p[0] * 3600 + p[1] * 60 + p[2] if len(p) == 3 else p[0] * 60 + p[1]


def simplified(text):
    """Characters OpenCC s2tw would change one by one, i.e. simplified forms (TW_OK: forms s2t changes
    that Taiwan uses anyway)."""
    return sum(1 for c in text if "一" <= c <= "鿿" and c not in TW_OK and _S2T.convert(c) != c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True)
    ap.add_argument("--rec", help="gold dir with 'recoverable' (and 'part' from --locate): score those points only")
    ap.add_argument("--gold", help="gold dir whose points carry [ts] (IVOD): used to locate points in thirds")
    ap.add_argument("--journals", help="reading run dir: prefill/decode tokens and meeting length")
    ap.add_argument("--convert", help="convert_targets.py output dir: conversion token usage")
    ap.add_argument("--budgets", default="500,1000,1500")
    ap.add_argument("--phone-pp", type=float, default=43.0)
    ap.add_argument("--phone-tg", type=float, default=4.1)
    a = ap.parse_args()
    rep = json.load(open(a.report, encoding="utf-8"))
    budgets = [int(b) for b in a.budgets.split(",")]
    m = {k: [] for k in ["recall", "exact", "pts100", "repeats", "worst", "simp", "chars"] + [f"r@{b}" for b in budgets]}
    eff = {k: [] for k in ["units_h", "read_pp_h", "read_tg_h", "conv_pp_h", "conv_tg_h", "conv_min", "pts_per_min"]}
    for row in rep["rows"]:
        if "units" not in row:
            raise SystemExit(f"{a.report}: not a --units report")
        sid, us = row["id"], row["units"]
        n = row["n_points"]
        gold = json.load(open(os.path.join(a.rec or a.gold, sid + ".json"), encoding="utf-8")) if (a.rec or a.gold) else None
        R = set(gold["recoverable"]) if a.rec else set(range(1, n + 1))
        if not R:
            continue
        where = {int(k): v for k, v in row["where"].items()}
        cov = set(where) & R
        ends, c = [], 0
        for u in us:
            c += len(CITE.sub("", u).strip())
            ends.append(c)
        chars = ends[-1] if ends else 0
        m["chars"].append(chars)
        m["recall"].append(len(cov) / len(R))
        m["exact"].append(len(set(row.get("exact", [])) & R) / len(R))
        for b in budgets:
            m[f"r@{b}"].append(sum(1 for i in cov if where[i] and ends[min(where[i]) - 1] <= b) / len(R))
        m["pts100"].append(100 * len(cov) / max(1, chars))
        blk = row.get("blocks") or [0] * len(us)
        m["repeats"].append(len({r[0] for r in row.get("repeats", []) if blk[r[0] - 1] == blk[r[1] - 1]}) / max(1, len(us)))
        m["simp"].append(1000 * simplified("".join(us)) / max(1, chars))
        meeting_s = None
        jr = json.load(open(os.path.join(a.journals, sid + ".json"), encoding="utf-8")) if a.journals else None
        if jr:
            meeting_s = jr["timing"]["meeting_s"]
        part = None
        if a.rec and gold.get("part"):
            part = {i + 1: p for i, p in enumerate(gold["part"]) if p}
        elif a.gold and meeting_s:
            part = {}
            for i, p in enumerate(gold["summary"], 1):
                ts = CITE.findall(p)
                if ts:
                    part[i] = min(3, 1 + int(3 * sec(ts[0]) / meeting_s))
        if part:
            per = [[i for i in R if part.get(i) == t] for t in (1, 2, 3)]
            m["worst"].append(min(len(set(p) & cov) / len(p) for p in per if p))
        if jr and meeting_s:
            h = meeting_s / 3600
            eff["units_h"].append(len(us) / h)                # list length per meeting hour (length gaming check)
            eff["read_pp_h"].append(jr.get("prefill_tokens", 0) / h)
            eff["read_tg_h"].append(jr.get("decode_tokens", 0) / h)
            if a.convert and os.path.exists(os.path.join(a.convert, sid + ".json")):
                u = json.load(open(os.path.join(a.convert, sid + ".json"), encoding="utf-8")).get("usage") or {}
                if u.get("calls"):
                    eff["conv_pp_h"].append(u["prompt_tokens"] / h)
                    eff["conv_tg_h"].append(u["completion_tokens"] / h)
                    mins = (u["prompt_tokens"] / a.phone_pp + u["completion_tokens"] / a.phone_tg) / 60
                    eff["conv_min"].append(mins)
                    eff["pts_per_min"].append(len(cov) / max(mins, 1e-6))
    mean = lambda x: statistics.mean(x) if x else float("nan")
    q = f"{a.report}: n={len(m['recall'])} recall {mean(m['recall']):.2f} exact {mean(m['exact']):.2f} " + \
        " ".join(f"r@{b} {mean(m[f'r@{b}']):.2f}" for b in budgets) + \
        f" | chars {mean(m['chars']):.0f} pts/100c {mean(m['pts100']):.2f} repeats {mean(m['repeats']):.0%}" + \
        f" worst-third {mean(m['worst']):.2f} (n={len(m['worst'])}) simp/1k {mean(m['simp']):.1f}"
    print(q)
    if eff["read_pp_h"]:
        print(f"  efficiency per meeting hour: units {mean(eff['units_h']):.0f}, reading {mean(eff['read_pp_h']):.0f} pp / {mean(eff['read_tg_h']):.0f} tg"
              + (f", conversion {mean(eff['conv_pp_h']):.0f} pp / {mean(eff['conv_tg_h']):.0f} tg; conversion "
                 f"{mean(eff['conv_min']):.1f} phone-min (pp {a.phone_pp:g}, tg {a.phone_tg:g}), "
                 f"{mean(eff['pts_per_min']):.1f} points per phone-min" if eff["conv_pp_h"] else ""))


if __name__ == "__main__":
    main()
