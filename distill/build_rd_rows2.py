"""2026-11-10 SFT round 2 rows (plans/spark_dpo5.md B3): the rdsft1 targets (runs/student/rdt2-TAG-c2) + at most one on-policy
sample per pool session (runs/student/PREFIX-TAG-s{k}-clean, flagged sentences deleted by distill/rd_filter.py). An on-policy
sample is eligible if its raw output stopped before the cap, the cleaned text has a valid RD format (eval/rd_shape.py), <= 10 %
duplicate sentences, no sentence with >= 3 anchors and a length within --band of the duration target; the one with the fewest
deleted sentences is kept. The prompt carries the REAL target length rounded to 100 (user 2026-11-10; only 48/155 rdsft1
targets were inside the band their prompt asked for); inference keeps rd_len. Selection sessions (data/split_rdsel_*) are refused.
Usage: build_rd_rows2.py --prefix rdb1 --out data/spark_rdsft2_rows.jsonl [--onpolicy all|missing|none]"""
import argparse, json, os, re, statistics, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from distill.lfm3_sft import heldout_sessions  # noqa: E402
from eval.rd_shape import shape, CAN  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--prefix", default="rdb1"); ap.add_argument("--base-prefix", default="rdt2"); ap.add_argument("--out", required=True)
ap.add_argument("--k", type=int, default=8); ap.add_argument("--band", default="0.6,1.4"); ap.add_argument("--onpolicy", choices=["all", "missing", "none"], default="all")
ap.add_argument("--specs", nargs="+", default=["moneyshow:data/moneyshow/transcripts", "ivod:data/v2/transcripts", "alimeeting:data/alimeeting/transcripts", "aishell4:data/aishell4/transcripts"])
ap.add_argument("--clean-suffix", default="-clean", help="2026-11-10 stage C: -corr = rd_correct.py output")
ap.add_argument("--plan", action="store_true", help="2026-11-10 plan arm: PROMPT_PROSE_RD_PLAN and a code-built plan line (topic + time range) before each target")
a = ap.parse_args(); root = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); lo, hi = map(float, a.band.split(","))


def wq(y, tx):
    """Worst of the 4 meeting quarters: share of its 5-min windows cited by the sample (first anchor of each sentence)."""
    sec = lambda t: sum(int(x) * 60 ** i for i, x in enumerate(reversed(t.split(":"))))
    ts = [sec(t) for t in re.findall(r"^\[(\d+(?::\d+)+)\]", tx, re.M)]; t0, t1 = min(ts), max(ts); n = (t1 - t0) // 300 + 1
    hit = {(sec(m) - t0) // 300 for m in re.findall(r"\[(\d+(?::\d+)+)\]", y) if 0 <= (sec(m) - t0) // 300 < n}
    if n < 4:
        return len(hit) / n
    return min(len({h for h in hit if h * 4 // n == k}) / max(1, len([w for w in range(n) if w * 4 // n == k])) for k in range(4))
P = re.search(r'PROMPT_PROSE_RD = """(.*?)"""', open(f"{root}/eval/onepass_summary.py", encoding="utf-8").read(), re.S).group(1)
if a.plan:
    _s = open(f"{root}/eval/onepass_summary.py", encoding="utf-8").read(); _ns = {"re": re, "PROMPT_PROSE_RD": P}
    exec(_s[_s.index("RD_PLAN_LINE = "):_s.index("def rd_len(tx):")], _ns); rd_plan = _ns["rd_plan"]; P = _ns["PROMPT_PROSE_RD_PLAN"]
held = heldout_sessions(root); n = {}; st = {}; ratios = []
nsent = lambda p: sum(1 for l in p.splitlines() if l.strip() and not l.strip().startswith("#") for x in re.split(r"(?<=[。！？])", l) if CAN.search(x))


def row(sid, tx, y):
    L = max(300, round(len(y) / 100) * 100)
    if a.plan:
        y = rd_plan(y) + "\n\n" + y
    return json.dumps({"session": sid, "messages": [{"role": "user", "content": P.format(tx=tx, len=f"{L - 100} 至 {L + 100}")}, {"role": "assistant", "content": y}], "loss_turns": [1]}, ensure_ascii=False) + "\n"


with open(a.out, "w", encoding="utf-8") as f:
    for spec in a.specs:
        tag, tr = spec.split(":"); sel = set(json.load(open(f"data/split_rdsel_{tag}.json"))["heldout"]); base = set()
        d = f"runs/student/{a.base_prefix}-{tag}-c2"
        for fn in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            sid = fn[:-5]
            if sid in held or sid in sel:
                st["base_refused"] = st.get("base_refused", 0) + 1; continue
            f.write(row(sid, open(f"{tr}/{sid}.txt", encoding="utf-8").read(), json.load(open(f"{d}/{fn}", encoding="utf-8"))["prose"].strip()))
            base.add(sid); n[tag + "_base"] = n.get(tag + "_base", 0) + 1
        if a.onpolicy == "none":
            continue
        for sid in json.load(open(f"data/split_rdb_{tag}.json"))["heldout"]:
            assert sid not in held and sid not in sel
            if a.onpolicy == "missing" and sid in base:
                continue
            tx = open(f"{tr}/{sid}.txt", encoding="utf-8").read(); best = None
            for k in range(a.k):
                c = f"runs/student/{a.prefix}-{tag}-s{k}{a.clean_suffix}/{sid}.json"; r = f"runs/student/{a.prefix}-{tag}-s{k}raw/{sid}.json"
                if not os.path.exists(c) or not os.path.exists(r):
                    st["no_clean"] = st.get("no_clean", 0) + 1; continue
                rj = json.load(open(r, encoding="utf-8")); y = json.load(open(c, encoding="utf-8"))["prose"].strip(); s = shape(y, tx)
                why = ("capped" if (rj.get("usage") or {}).get("completion_tokens", 0) >= 2990 else "format" if not s["valid"] else "dup" if s["dup"] > 0.1
                       else "length" if not lo <= s["ratio"] <= hi else "spam" if any(len(CAN.findall(x)) >= 3 for x in re.split(r"(?<=[。！？])", y)) else "")
                if why:
                    st[why] = st.get(why, 0) + 1; continue
                st["eligible"] = st.get("eligible", 0) + 1
                drop = 1 - nsent(y) / max(1, nsent(rj["prose"])); key = (-round(wq(y, tx), 1), round(drop, 2), abs(s["ratio"] - 1))   # 2026-11-10 coverage lever: worst meeting quarter first
                if best is None or key < best[0]:
                    best = (key, y, s["ratio"])
            if best:
                f.write(row(sid, tx, best[1])); n[tag + "_onp"] = n.get(tag + "_onp", 0) + 1; ratios.append(best[2])
            else:
                st["session_without_sample"] = st.get("session_without_sample", 0) + 1
print(n, st)
if ratios:
    print("on-policy len/target median", round(statistics.median(ratios), 2))
