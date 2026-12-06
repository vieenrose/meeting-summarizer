"""2026-11-02 LFM3 one-pass DPO pairs: K student samples per train session, each judged sentence-by-sentence against
the transcript (judge_prose_tx, Gemma-4-31B local). Score = contradicted + 0.5*unsupported + 1 per 100 tokens over 600.
chosen = best, rejected = worst, kept if gap >= 2. Rows for distill/dpo_hf.py --lfm3."""
import json, os, re, sys
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); D, K, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
src = open(os.path.join(root, "eval/onepass_summary.py"), encoding="utf-8").read()
PROMPT = re.search(r'PROMPT_500 = """(.*?)"""', src, re.S).group(1)
TR = {"moneyshow_": "data/moneyshow/transcripts", "alimeeting_": "data/alimeeting/transcripts", "ivod_": "data/v2/transcripts"}
sc = {}
for k in range(K):
    rows = json.load(open(f"{D}/judge_s{k}.json"))["rows"]
    for r in rows:
        d = sc.setdefault((r["id"], k), [0.0]); d[0] += {"contradicted": 1, "unsupported": 0.5}.get(r["verdict"], 0)
n = 0; f = open(out, "w", encoding="utf-8")
for sid in sorted({s for s, _ in sc}):
    c = []
    for k in range(K):
        p = f"{D}/s{k}/{sid}.json"
        if (sid, k) in sc and os.path.exists(p):
            j = json.load(open(p)); toks = (j.get("usage") or {}).get("completion_tokens", 0)
            if j["prose"].startswith("重點清單"):
                c.append((sc[(sid, k)][0] + max(0, toks - 600) / 100, j["prose"]))
    if len(c) < 2: continue
    c.sort(key=lambda x: x[0])
    if c[-1][0] - c[0][0] < 2: continue
    tr = next(v for p, v in TR.items() if sid.startswith(p))
    tx = open(os.path.join(root, tr, sid + ".txt"), encoding="utf-8").read()
    f.write(json.dumps({"session": sid, "prompt": [{"role": "user", "content": PROMPT.format(tx=tx)}], "chosen": c[0][1],
                        "rejected": c[-1][1], "weight": 1.0}, ensure_ascii=False) + "\n"); n += 1
print("pairs", n)
