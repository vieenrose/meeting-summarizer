"""2026-11-13 v5: sentence-level DPO rows from v5_sent_g0.py output. chosen = supported alternative closest (edit distance) to the
contradicted sentence; rejected = that sentence. Usage: v5_sent_pairs.py IN.jsonl OUT.jsonl"""
import json, sys
def ed(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]
n = 0
with open(sys.argv[2], "w", encoding="utf-8") as f:
    for l in open(sys.argv[1]):
        r = json.loads(l); rej = r["rejected"].strip()
        ok = [x for x, v in zip(r["alts"], r["verdicts"]) if v == "supported" and x.strip() != rej]
        if not ok: continue
        ch = min(ok, key=lambda x: ed(x, rej))
        f.write(json.dumps(dict(session=r["session"], dom=r["dom"], prompt=r["prompt"], prefix=r["prefix"], chosen=ch, rejected=rej, weight=1.0), ensure_ascii=False) + "\n"); n += 1
print("pairs", n)
