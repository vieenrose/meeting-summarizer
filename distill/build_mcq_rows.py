"""2026-11-11 MCQ round 1 rows (goal: Spark as close as possible to q38 RD on the calibrated salient MCQ, judge = q38 thinking, summary only).
Per pool meeting, the 8 on-policy samples of the control (runs/student/pool-rdsft1p1t9s{1..8}-{D}, T=0.9, grammar + plan) carry an MCQ score
(reports/pool_cal40q/seedscore-{D}.json, share of calibrated questions answered from the summary) and q38 contradiction verdicts
(reports/spark/pool-rdsft1p1t9s{s}-{D}-flat.json). A sample is eligible if its RD shape is valid, <= 10 % duplicate sentences and
<= --max-contr contradicted sentences; utility = mcq - contradicted share. Arms:
  best  : the best eligible sample per meeting, kept only if it beats the meeting's mean by --margin (else the meeting gives no row)
  mix   : best + the q38 RD summary of the meeting (runs/student/q38rdA-pool-{D}) as a second row
  top3  : up to 3 eligible samples per meeting, each at least ONE question above the meeting mean (review 2026-11-11: a 0.05 margin is under one question)
Row format = build_rd_rows2.py --plan (real target length in the prompt, code-built plan line before the target). Held-out and selection sessions are refused.
Usage: build_mcq_rows.py --arm best|mix --out data/spark_mcq1_rows.jsonl"""
import argparse, json, os, re, statistics as st, sys
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, root)
from distill.lfm3_sft import heldout_sessions  # noqa: E402
from eval.rd_shape import shape  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--arm", choices=["best", "mix", "top3"], required=True); ap.add_argument("--out", required=True)
ap.add_argument("--margin", type=float, default=0.05); ap.add_argument("--max-contr", type=float, default=0.15); a = ap.parse_args()
_s = open(f"{root}/eval/onepass_summary.py", encoding="utf-8").read(); _ns = {"re": re, "PROMPT_PROSE_RD": re.search(r'PROMPT_PROSE_RD = """(.*?)"""', _s, re.S).group(1)}
exec(_s[_s.index("RD_PLAN_LINE = "):_s.index("def rd_len(tx):")], _ns); rd_plan = _ns["rd_plan"]; P = _ns["PROMPT_PROSE_RD_PLAN"]
held = heldout_sessions(root); n = {}; gain = []


def row(sid, tx, y):
    L = max(300, round(len(y) / 100) * 100)
    return json.dumps({"session": sid, "messages": [{"role": "user", "content": P.format(tx=tx, len=f"{L - 100} 至 {L + 100}")}, {"role": "assistant", "content": rd_plan(y) + "\n\n" + y}], "loss_turns": [1]}, ensure_ascii=False) + "\n"


with open(a.out, "w", encoding="utf-8") as f:
    for D, tr in [("moneyshow", "data/moneyshow/transcripts"), ("ivod", "data/v2/transcripts"), ("alimeeting", "data/alimeeting/transcripts"), ("aishell4", "data/aishell4/transcripts")]:
        S = json.load(open(f"reports/pool_cal40q/seedscore-{D}.json")); sel = set(json.load(open(f"data/split_rdsel_{D}.json"))["heldout"]); C = {}
        for s in range(1, 9):
            L = f"reports/spark/pool-rdsft1p1t9s{s}-{D}L-flat.json"   # the 8 long IVOD sessions were judged apart (never exclude long meetings)
            for r in json.load(open(f"reports/spark/pool-rdsft1p1t9s{s}-{D}-flat.json"))["rows"] + (json.load(open(L))["rows"] if os.path.exists(L) else []):
                c = C.setdefault((r["id"], s), [0, 0]); c[0] += 1; c[1] += r.get("verdict") == "contradicted"
        for sid, v in S.items():
            assert sid not in held and sid not in sel, sid
            tx = open(f"{tr}/{sid}.txt", encoding="utf-8").read(); el = {}
            for s, m in v.items():
                y = json.load(open(f"runs/student/pool-rdsft1p1t9s{s}-{D}/{sid}.json", encoding="utf-8"))["prose"].strip(); sh = shape(y, tx); c = C.get((sid, int(s)))
                if sh["valid"] and sh["dup"] <= 0.1 and c and c[1] / c[0] <= a.max_contr: el[s] = (m - c[1] / c[0], m, y)
            mean = st.mean(v.values())
            nq = len(json.load(open(f"data/qa_s40_cal/{D}/{sid}.json"))["questions"]); mg = 1 / nq if a.arm == "top3" else a.margin
            for u, m, y in sorted(el.values(), key=lambda x: -x[0])[:3 if a.arm == "top3" else 1]:
                if m >= mean + mg - 1e-9: f.write(row(sid, tx, y)); n[D + "_best"] = n.get(D + "_best", 0) + 1; gain.append((m, mean))
            q = f"runs/student/q38rdA-pool-{D}/{sid}.json"
            if a.arm == "mix" and os.path.exists(q):
                y = json.load(open(q, encoding="utf-8"))["prose"].strip()
                if shape(y, tx)["valid"]: f.write(row(sid, tx, y)); n[D + "_q38"] = n.get(D + "_q38", 0) + 1
print(a.out, n, "rows", sum(n.values()), "| kept best: mcq %.2f vs meeting mean %.2f" % (st.mean(g[0] for g in gain), st.mean(g[1] for g in gain)))
