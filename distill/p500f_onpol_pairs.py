"""DPO pairs from on-policy p500f1 Q4_0 samples (2026-11-05), prompt PROMPT_PROSE_500F.
Score per sample = (contradicted + 0.5*unsupported) / judged sentences (Haiku judge_prose_tx --retrieve-uncited)
+ 1 if the prose is outside 250-1100 chars. chosen = lowest, rejected = highest, kept if gap >= 0.15.
Sessions of data/split_lfm3_select.json are excluded (selection split). Prompts over --max-chars are dropped.
Usage: python3 distill/p500f_onpol_pairs.py OUT.jsonl [--max-chars 60000]"""
import argparse, glob, json, os, re
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--max-chars", type=int, default=60000)
ap.add_argument("--tag", default="p500f1"); a = ap.parse_args()
src = open(os.path.join(root, "eval/onepass_summary.py"), encoding="utf-8").read()
PROMPT = re.search(r'PROMPT_PROSE_500F = """(.*?)"""', src, re.S).group(1)
excl = set(json.load(open(f"{root}/data/split_lfm3_select.json"))["heldout"])
DOMS = {"ms": "data/moneyshow/transcripts", "ali": "data/alimeeting/transcripts", "a4a": "data/aishell4/transcripts",
        "a4b": "data/aishell4/transcripts", "ivod": "data/v2/transcripts"}
out = open(a.out, "w", encoding="utf-8"); st = dict(pairs=0, tie=0, long=0, excl=0)
for dom, tdir in DOMS.items():
    per = {}
    for jf in sorted(glob.glob(f"{root}/reports/onpol_{a.tag}/tx_{dom}-s*.json")):
        seed = jf.rsplit("-", 1)[1][:-5]; bad = {}; n = {}
        for r in json.load(open(jf))["rows"]:
            if r["verdict"] == "unparsed": continue   # judge call failed (quota), not a model error
            n[r["id"]] = n.get(r["id"], 0) + 1
            bad[r["id"]] = bad.get(r["id"], 0) + {"contradicted": 1, "unsupported": 0.5}.get(r["verdict"], 0)
        for sid in n:
            p = f"{root}/runs/student/onpol-{a.tag}-{dom}-{seed}/{sid}.json"
            if os.path.exists(p):
                prose = json.load(open(p))["prose"]
                per.setdefault(sid, []).append((bad[sid] / n[sid] + (0 if 250 <= len(prose) <= 1100 else 1), prose))
    for sid, c in sorted(per.items()):
        if sid in excl: st["excl"] += 1; continue
        if len(c) < 2: continue
        c.sort(key=lambda x: x[0])
        if c[-1][0] - c[0][0] < 0.15: st["tie"] += 1; continue
        tx = open(f"{root}/{tdir}/{sid}.txt", encoding="utf-8").read()
        if len(tx) > a.max_chars: st["long"] += 1; continue
        out.write(json.dumps({"session": sid, "prompt": [{"role": "user", "content": PROMPT.format(tx=tx)}],
                              "chosen": c[0][1], "rejected": c[-1][1], "weight": 1.0}, ensure_ascii=False) + "\n"); st["pairs"] += 1
print(st)
