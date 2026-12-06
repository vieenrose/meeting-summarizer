"""2026-11-12 MCQ round 2 pairs (round 1: SFT on the best own sample = -0.09 on dev, last third 0.26 -> 0.15; imitation of own samples closed).
Preference pairs for distill/dpo_masked.py from the same 8 on-policy pool samples per meeting (runs/student/pool-rdsft1p1t9s{1..8}-{D}):
- per sample: MCQ share correct per third of the meeting (reports/pool_cal40q/[unp-]pool-...json), contradicted share (q38 verdicts).
- utility = 0.5*mcq + 0.5*(worst non-empty third) - contradicted share   → a sample empty on the end of the meeting cannot win.
- both sides have a valid RD shape and <= 10 % duplicates (the pair is about content, not format); chosen contradicted <= --max-contr and <= rejected + 0.02;
  length ratio chosen/rejected in [0.75, 1.5] (no length shortcut); chosen >= --gap questions above the rejected AND worst third not lower.
- up to --per pairs per meeting (best vs worst, 2nd vs 2nd worst). Whole text in the loss, one part per section; c_eos=1 (use --full-nll / --eos-w).
Row text = plan line + summary, as in build_mcq_rows.py. Usage: build_mcq_pairs.py --out data/spark_mcq2_pairs.jsonl"""
import argparse, glob, json, os, re, statistics as st, sys
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, root)
from distill.lfm3_sft import heldout_sessions  # noqa: E402
from eval.rd_shape import shape  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--gap", type=int, default=2); ap.add_argument("--per", type=int, default=2); ap.add_argument("--max-contr", type=float, default=0.15); a = ap.parse_args()
_s = open(f"{root}/eval/onepass_summary.py", encoding="utf-8").read(); _ns = {"re": re, "PROMPT_PROSE_RD": re.search(r'PROMPT_PROSE_RD = """(.*?)"""', _s, re.S).group(1)}
exec(_s[_s.index("RD_PLAN_LINE = "):_s.index("def rd_len(tx):")], _ns); rd_plan = _ns["rd_plan"]; P = _ns["PROMPT_PROSE_RD_PLAN"]
held = heldout_sessions(root); n = {}; stat = []
parts = lambda y: [[p, 1] for p in re.split(r"(?=\n## )", rd_plan(y) + "\n\n" + y) if p]
with open(a.out, "w", encoding="utf-8") as f:
    for D, tr in [("moneyshow", "data/moneyshow/transcripts"), ("ivod", "data/v2/transcripts"), ("alimeeting", "data/alimeeting/transcripts"), ("aishell4", "data/aishell4/transcripts")]:
        sel = set(json.load(open(f"data/split_rdsel_{D}.json"))["heldout"]); S = {}; C = {}
        for s in range(1, 9):
            for fn in [f"reports/pool_cal40q/pool-rdsft1p1t9s{s}-{D}.json"] + sorted(glob.glob(f"reports/pool_cal40q/unp*-pool-rdsft1p1t9s{s}-{D}.json")):
                for r in json.load(open(fn))["rows"]:
                    if "v" in r and r["n"] and not r.get("missing"): S.setdefault(r["id"], {})[s] = r
            for fn in (f"reports/spark/pool-rdsft1p1t9s{s}-{D}-flat.json", f"reports/spark/pool-rdsft1p1t9s{s}-{D}L-flat.json"):
                for r in json.load(open(fn))["rows"] if os.path.exists(fn) else []:
                    c = C.setdefault((r["id"], s), [0, 0]); c[0] += 1; c[1] += r.get("verdict") == "contradicted"
        for sid, v in S.items():
            assert sid not in held and sid not in sel, sid
            tx = open(f"{tr}/{sid}.txt", encoding="utf-8").read(); el = []
            for s, r in v.items():
                y = json.load(open(f"runs/student/pool-rdsft1p1t9s{s}-{D}/{sid}.json", encoding="utf-8"))["prose"].strip(); sh = shape(y, tx); c = C.get((sid, s))
                if not (sh["valid"] and sh["dup"] <= 0.1 and c): continue
                th = [[], [], []]
                for x, sl, t in zip(r["v"], r["slice"], r["trap"]):
                    if not t: th[min(2, sl * 3 // r["slices"])].append(x == 1)
                k = r["v"].count(1); w = min(sum(t) / len(t) for t in th if t); ct = c[1] / c[0]
                el.append({"u": 0.5 * k / r["n"] + 0.5 * w - ct, "k": k, "w": w, "ct": ct, "y": y, "n": r["n"]})
            el.sort(key=lambda e: -e["u"]); used = 0
            for i in range(min(a.per, len(el) // 2)):
                c, r = el[i], el[-1 - i]
                if c["k"] - r["k"] >= a.gap and c["w"] >= r["w"] and c["ct"] <= a.max_contr and c["ct"] <= r["ct"] + 0.02 and 0.75 <= len(c["y"]) / len(r["y"]) <= 1.5:
                    L = max(300, round(len(c["y"]) / 100) * 100)
                    f.write(json.dumps({"session": sid, "domain": D, "prompt": [{"role": "user", "content": P.format(tx=tx, len=f"{L - 100} 至 {L + 100}")}], "c_parts": parts(c["y"]), "r_parts": parts(r["y"]), "c_eos": 1,
                                        "gap": c["k"] - r["k"]}, ensure_ascii=False) + "\n"); used += 1; stat.append((c["k"] / c["n"], r["k"] / r["n"], c["w"], r["w"], c["ct"], r["ct"], len(c["y"]), len(r["y"])))
            n[D] = n.get(D, 0) + used; n[D + "_meetings"] = n.get(D + "_meetings", 0) + (used > 0)
m = lambda i: st.mean(x[i] for x in stat)
print(a.out, n, "pairs", len(stat), f"| chosen vs rejected: mcq {m(0):.2f}/{m(1):.2f} worst third {m(2):.2f}/{m(3):.2f} contradicted {m(4):.2f}/{m(5):.2f} chars {m(6):.0f}/{m(7):.0f}")
