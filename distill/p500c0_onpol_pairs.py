"""Pairs for distill/dpo_hf.py --lfm3 from zero-shot Q4_0 on-policy samples (2026-11-04).
Score per sample = contradicted + 0.5*unsupported (Haiku judge_prose_tx rows) + 1 if the prose is outside 250-900 chars.
chosen = lowest score, rejected = highest score, kept if the gap >= 1. Ties are skipped.
Usage: python3 distill/p500c0_onpol_pairs.py data/p500c0_onpol/pairs.jsonl"""
import glob, json, os, re, sys
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
src = open(os.path.join(root, "eval/onepass_summary.py"), encoding="utf-8").read()
PROMPT = re.search(r'PROMPT_PROSE_500 = """(.*?)"""', src, re.S).group(1)
DOMS = {"ms": ("data/split_1ptrain_ms.json", "data/moneyshow/transcripts"),
        "ali": ("data/split_1ptrain_ali.json", "data/alimeeting/transcripts"),
        "a4a": ("data/split_a4train_a.json", "data/aishell4/transcripts"),
        "a4b": ("data/split_a4train_b.json", "data/aishell4/transcripts"),
        "ivod": ("data/split_1ptrain_ivod.json", "data/v2/transcripts")}
out = open(sys.argv[1], "w", encoding="utf-8"); n = 0; tie = 0
for dom, (split, tdir) in DOMS.items():
    seeds = sorted(glob.glob(f"{root}/reports/onpol_p500c0/tx_{dom}-s*.json"))
    per = {}   # (session, seed) -> (score, prose)
    for jf in seeds:
        seed = jf.rsplit("-", 1)[1][:-5]
        j = json.load(open(jf)); sc = {}
        for r in j["rows"]:
            sc[r["id"]] = sc.get(r["id"], 0) + {"contradicted": 1, "unsupported": 0.5}.get(r["verdict"], 0)
        for sid, s in sc.items():
            p = f"{root}/runs/student/onpol-p500c0-{dom}-{seed}/{sid}.json"
            if os.path.exists(p):
                prose = json.load(open(p))["prose"]
                pen = 0 if 250 <= len(prose) <= 900 else 1
                per[(sid, seed)] = (s + pen, prose)
    for sid in sorted({s for s, _ in per}):
        c = sorted(per[(s, k)] for (s, k) in per if s == sid)
        if len(c) < 2: continue
        if c[-1][0] - c[0][0] < 1: tie += 1; continue
        tx = open(f"{root}/{tdir}/{sid}.txt", encoding="utf-8").read()
        prompt = [{"role": "user", "content": PROMPT.format(tx=tx)}]
        out.write(json.dumps({"session": sid, "prompt": prompt, "chosen": c[0][1], "rejected": c[-1][1], "weight": 1.0}, ensure_ascii=False) + "\n"); n += 1
print("pairs", n, "ties", tie)
