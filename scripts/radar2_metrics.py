#!/usr/bin/env python3
"""Radar 2 metrics from the Gemini-Web (hydroW) verdicts. Run from the repo root.
1. checks that all replies in ~/.cache/v6_radar_replies/replies_251 parse (JSON array, verdicts valid)
2. per-arm / per-set contradiction rate, chars per contradiction, unsupported %, d3 (constants from the logs)
Writes reports/v5_contr_hydroW/radar2_metrics.json and prints a markdown table."""
import glob, json, os, re
W = "reports/v5_contr_hydroW/"
ARMS = {  # arm -> run prefix pattern per set
    "e4b mobile ft v2": "s5-{s}-e4bOPD", "e4b mobile": "s5-{s}-e4bStock",
    "Prime6-3.5GB": "ltD2S12K8ML07Gm6NL-n32k-{s}-s1", "Bolt 4GB": "boltBaseQ4ML07Gm6NL-n32k-{s}-s1"}
SETS = ("msdev", "q12", "ali20")
D3 = {"e4b mobile ft v2": (0.692, 0.744, 0.646), "e4b mobile": (0.602, 0.653, 0.604),
      "Prime6-3.5GB": (0.677, 0.682, 0.735), "Bolt 4GB": (0.526, 0.619, 0.634), "Prime6-2GB": (0.5990, 0.5417, 0.7027)}
V = ("supported", "minor", "contradicted", "unsupported")
# --- 1. replies
rep = sorted(glob.glob(os.path.expanduser("~/.cache/v6_radar_replies/replies_251/*.txt")))
bad, per_arm = [], {}
for f in rep:
    try:
        a = json.loads(re.search(r"\[\s*\{.*\}\s*\]", open(f, encoding="utf-8").read(), re.S).group(0))
        assert a and all(x.get("verdict") in V for x in a)
    except Exception as e:
        bad.append(os.path.basename(f)); continue
    k = next(n for n, p in ARMS.items() if re.match(p.format(s="(msdev|q12|ali20)") + "__", os.path.basename(f)))
    per_arm[k] = per_arm.get(k, 0) + 1
out = {"replies": len(rep), "unparsed_replies": bad, "replies_per_arm": per_arm, "arms": {}}
# --- 2. metrics from the per-run reports (all units judged, cache hit => 0 'unparsed')
for arm, pat in ARMS.items():
    o = {"sets": {}}
    for s in SETS:
        rows = json.load(open(W + pat.format(s=s) + ".json", encoding="utf-8"))["rows"]
        n = len(rows); ch = sum(len(r["sentence"]) for r in rows)
        c = sum(r["verdict"] == "contradicted" for r in rows); u = sum(r["verdict"] == "unsupported" for r in rows)
        o["sets"][s] = dict(units=n, chars=ch, contradicted=c, unsupported=u, unparsed=sum(r["verdict"] == "unparsed" for r in rows),
                            contr_per_1000_chars=1000 * c / ch, chars_per_contr=ch / max(c, 1), contr_rate_pct=100 * c / n, unsup_pct=100 * u / n)
    S = o["sets"].values()
    o["contr_per_1000_chars_mean3"] = sum(x["contr_per_1000_chars"] for x in S) / 3
    o["chars_per_contr_mean3"] = 1000 / o["contr_per_1000_chars_mean3"]
    o["contr_rate_pct_mean3"] = sum(x["contr_rate_pct"] for x in S) / 3
    o["unsup_pct_mean3"] = sum(x["unsup_pct"] for x in S) / 3
    o["unparsed_units"] = sum(x["unparsed"] for x in S)
    o["d3"] = dict(zip(SETS, D3[arm])); o["d3_mean3"] = sum(D3[arm]) / 3
    out["arms"][arm] = o
# Prime6-2GB: 67 Gemini-Web Hydrogen lots (p62gb_judge, synced from AIW ~/.cache/v6_p62gb_judge/verdicts.json); same rule as eval/judge_hydrogen.py: minor -> supported
rows_all = json.load(open(W + "p62gb_verdicts.json", encoding="utf-8"))
o = {"sets": {}}
for s_ in SETS:
    rows = [dict(r, verdict="supported" if r["raw_verdict"] == "minor" else r["raw_verdict"]) for r in rows_all if r["set"] == s_]
    n = len(rows); ch = sum(len(r["sentence"]) for r in rows)
    c = sum(r["verdict"] == "contradicted" for r in rows); u = sum(r["verdict"] == "unsupported" for r in rows)
    o["sets"][s_] = dict(units=n, chars=ch, contradicted=c, unsupported=u, unparsed=0, contr_per_1000_chars=1000 * c / ch,
                         chars_per_contr=ch / max(c, 1), contr_rate_pct=100 * c / n, unsup_pct=100 * u / n)
S = o["sets"].values()
o["contr_per_1000_chars_mean3"] = sum(x["contr_per_1000_chars"] for x in S) / 3
o["chars_per_contr_mean3"] = 1000 / o["contr_per_1000_chars_mean3"]
o["contr_rate_pct_mean3"] = sum(x["contr_rate_pct"] for x in S) / 3
o["unsup_pct_mean3"] = sum(x["unsup_pct"] for x in S) / 3
o["unparsed_units"] = 0
o["d3"] = dict(zip(SETS, D3["Prime6-2GB"])); o["d3_mean3"] = 0.6145; o["crit2"] = "53/54"; o["crit7"] = "54/54"
out["arms"]["Prime6-2GB"] = o
json.dump(out, open(W + "radar2_metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"replies {len(rep)} unparsed {len(bad)} {bad} per arm {per_arm}")
print("| arm | units | contr % | chars/contr (3-set) | contr/1000ch | unsupported % | d3 | unparsed |\n|---|---|---|---|---|---|---|---|")
for a, o in out["arms"].items():
    if "sets" in o:
        print(f"| {a} | {sum(x['units'] for x in o['sets'].values())} | {o['contr_rate_pct_mean3']:.2f} | {o['chars_per_contr_mean3']:.0f} | {o['contr_per_1000_chars_mean3']:.2f} | {o['unsup_pct_mean3']:.2f} | {o['d3_mean3']:.4f} | {o['unparsed_units']} |")
    else: print(f"| {a} | n/a | n/a | n/a | n/a | n/a | {o['d3_mean3']:.4f} | n/a |")
