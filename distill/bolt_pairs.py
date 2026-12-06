"""2026-11-12 DPO pairs from the Bolt pool samples (same prompt, seeds 1..N) for distill/dpo_long.py.
Content pair: d3-turbo MCQ gap >= --gap questions, confirmed by q38 thinking (gap >= --gap2) when both samples have a q38 score
(--verified-only drops the unconfirmed), chosen clean (no defect), chosen/rejected length in 0.8-1.25, chosen not more
contradicted than rejected when both are judged. Defect pair: defective sample (junk tokens, repeated [0:00], repeated sentences) as
rejected vs a clean sample of the same meeting with score >= and length >= 0.8x; capped to --defect-share of all pairs.
Prompt rebuilt exactly as eval/onepass_summary.py --prose-rd --rd-plan (env RD_SENT_CHARS=36 RD_LEN_A=800 RD_LEN_B=500).
Usage: bolt_pairs.py OUT.jsonl SEED [SEED ...] [--gap 4] [--gap2 3] [--per-meeting 2] [--verified-only]"""
import argparse, collections, json, os, random, re
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("seeds", nargs="+", type=int)
ap.add_argument("--gap", type=int, default=4); ap.add_argument("--gap2", type=int, default=3); ap.add_argument("--per-meeting", type=int, default=2)
ap.add_argument("--verified-only", action="store_true"); ap.add_argument("--defect-share", type=float, default=0.25); ap.add_argument("--tag", default="pool-bolt4gbt5s")
a = ap.parse_args()
os.environ.update(RD_SENT_CHARS="36", RD_LEN_A="800", RD_LEN_B="500")
src = open(os.path.join(os.path.dirname(__file__), "../eval/onepass_summary.py"), encoding="utf-8").read()
ns = {}; exec(src[:src.index("\nap = argparse.ArgumentParser()")], ns)   # prompt constants + rd_len only
DOMS = {"moneyshow": "data/moneyshow/transcripts", "ivod": "data/v2/transcripts", "ivodL60k": "data/v2/transcripts_t60k", "alimeeting": "data/alimeeting/transcripts", "aishell4": "data/aishell4/transcripts"}
strip = lambda p: re.sub(r"\[\d+(?::\d+)+\]|\s|#|-", "", p)


def defect(p):
    an = re.findall(r"\[(\d+(?::\d+)+)\]", p); se = [s.strip() for s in re.split(r"[。\n]", p) if len(s.strip()) > 8]
    return bool(re.search(r"<\||\|>|tool_call", p)) or an.count("0:00") >= 2 or len(se) - len(set(se)) >= 2   # 2-19 % of samples; repeated anchors alone are normal (34-84 %)


def mcq(j, S, D):
    f = f"reports/pool_{j}/{a.tag}{S}-{D}.json"
    if not os.path.exists(f): return {}
    return {r["id"].replace(".json", ""): sum(v == 1 for v, t in zip(r["v"], r["trap"]) if not t) for r in json.load(open(f))["rows"] if "v" in r and not r.get("missing")}


def contr(S, D):
    f = f"reports/pool_contr/{a.tag}{S}-{D}.json"; c = collections.defaultdict(lambda: [0, 0])
    if os.path.exists(f):
        for r in json.load(open(f))["rows"]: c[r["id"]][0] += r.get("verdict") == "contradicted"; c[r["id"]][1] += 1
    return {k: v[0] / max(1, v[1]) for k, v in c.items()}


out = []; stat = collections.Counter()
for D, TR in DOMS.items():
    d3 = {S: mcq("d3", S, D) for S in a.seeds}; q = {S: mcq("mcq", S, D) for S in a.seeds}; ct = {S: contr(S, D) for S in a.seeds}
    for sid in sorted(set().union(*[set(v) for v in d3.values()])):
        sm = {}
        for S in a.seeds:
            f = f"runs/student/{a.tag}{S}-{D}/{sid}.json"
            if sid in d3[S] and os.path.exists(f):
                d = json.load(open(f)); p = d.get("prose") or ""
                if d.get("plan") and p: sm[S] = {"S": S, "text": d["plan"] + "\n\n" + p, "chars": len(strip(p)), "bad": defect(p), "d3": d3[S][sid], "q": q[S].get(sid), "c": ct[S].get(sid)}
        if len(sm) < 2: continue
        tx = open(f"{TR}/{sid}.txt").read(); prompt = [{"role": "user", "content": ns["PROMPT_PROSE_RD_PLAN"].format(tx=tx, len=ns["rd_len"](tx))}]
        stat[D + " samples"] += len(sm); stat[D + " defective"] += sum(s["bad"] for s in sm.values()); cand = []
        for c in sm.values():
            if c["bad"]: continue
            for r in sm.values():
                if r is c: continue
                both = c["q"] is not None and r["q"] is not None
                if both and c["q"] - r["q"] < (0 if r["bad"] else a.gap2): continue
                if c["c"] is not None and r["c"] is not None and c["c"] > r["c"] + 1e-9: continue
                if r["bad"]:
                    if c["d3"] >= r["d3"] and c["chars"] >= 0.8 * r["chars"]: cand.append(("defect", c["d3"] - r["d3"], both, c, r))
                elif c["d3"] - r["d3"] >= a.gap and 0.8 <= c["chars"] / max(1, r["chars"]) <= 1.25 and (both or not a.verified_only):
                    cand.append(("content", c["d3"] - r["d3"], both, c, r))
        for kind in ("content", "defect"):
            used = set(); n = 0
            for _, g, both, c, r in sorted((x for x in cand if x[0] == kind), key=lambda x: -x[1]):
                if c["S"] in used or r["S"] in used or n >= (a.per_meeting if kind == "content" else 1): continue
                used |= {c["S"], r["S"]}; n += 1; stat[f"{D} {kind}"] += 1; stat[f"{D} {kind} verified"] += both
                out.append({"session": sid, "dom": D, "kind": kind, "gap": g, "verified": both, "seeds": [c["S"], r["S"]], "chars": [c["chars"], r["chars"]],
                            "prompt": prompt, "chosen": c["text"], "rejected": r["text"], "weight": min(1.0, max(0.5, g / 6)) if kind == "content" else 0.5})
nc = sum(o["kind"] == "content" for o in out); cap = int(nc * a.defect_share / (1 - a.defect_share)); df = [o for o in out if o["kind"] == "defect"]
random.Random(0).shuffle(df); keep = {id(o) for o in df[:cap]}; out = [o for o in out if o["kind"] == "content" or id(o) in keep]
with open(a.out, "w", encoding="utf-8") as f:
    for o in out: f.write(json.dumps(o, ensure_ascii=False) + "\n")
for k in sorted(stat): print(k, stat[k])
print(f"content {nc} (verified {sum(o['verified'] for o in out if o['kind'] == 'content')}), defect kept {len(out) - nc} of {len(df)}, meetings {len({o['session'] for o in out})} -> {a.out}")
