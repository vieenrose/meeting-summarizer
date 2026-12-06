"""2026-11-15 phone-cost variant of the self-check gate: Bolt keeps the whole part (transcript + its own summary) in context and is
asked about one sentence at a time, with no excerpt re-read. Prefix is shared per part (cache_prompt, --parallel 1, jobs sorted by part),
so per-sentence cost on the phone ~ question tokens only. Score = P(contradicted) on the forced '{"verdict": "' prefix.
Same labels as v5_selfcheck_auc.py (q38 verdicts, bolt32T24 n32k seed 1). Gate: AUC vs supported >= 0.75 (excerpt variant: 0.80).
Usage: v5_selfcheck_ctx.py [--bolt http://127.0.0.1:8799] [--out reports/v5_selfcheck_ctx.json]
"""
import argparse, glob, json, os
import requests

ap = argparse.ArgumentParser(); ap.add_argument("--bolt", default="http://127.0.0.1:8799"); ap.add_argument("--seed", default="1")
ap.add_argument("--out", default="reports/v5_selfcheck_ctx.json"); a = ap.parse_args()
Q = """請根據上面的逐字稿，查核你剛寫的紀要中的這一句：
{sentence}

判斷這句話的每個事實（數字、條號、日期、人名或機關、誰主張什麼、通過或保留等結果）是否被逐字稿支持：
- supported：全部有依據（同音字、語音辨識錯字視為相同）；
- contradicted：至少一處與逐字稿相矛盾（數字或結果錯誤、張冠李戴、把建議寫成決議、把保留寫成通過）；
- unsupported：沒有矛盾，但至少一個具體事實在逐字稿中找不到依據。

只輸出 JSON：{{"verdict": "supported|contradicted|unsupported", "why": "簡短理由"}}"""


def auc(pos, neg):
    return sum((x > y) + 0.5 * (x == y) for x in pos for y in neg) / max(1, len(pos) * len(neg))


res = []
for d in ("msdev", "q12", "ali20"):
    rows = [r for r in json.load(open(f"reports/v5_contr/bolt32T24-n32k-{d}-s{a.seed}.json"))["rows"]
            if r["verdict"] in ("supported", "contradicted", "unsupported")]
    parts = {}
    for p in sorted(glob.glob(f"runs/v5parts/bolt32T24-n32k-{d}-s{a.seed}/*__p*.json")):
        k = os.path.basename(p)[:-5]; o = json.load(open(p))
        parts[k] = (open(f"data/v5/n32k/{d}/transcripts/{k}.txt", encoding="utf-8").read(), o.get("plan", "") + "\n\n" + o["prose"])
    miss = 0
    for k, (tx, out) in parts.items():
        sid = k.rsplit("__p", 1)[0]
        mine = [r for r in rows if r["id"] == sid and r["sentence"][:20] in out]
        msgs = [{"role": "user", "content": "以下是會議逐字稿，請寫紀要。\n\n" + tx}, {"role": "assistant", "content": out}]
        for r in mine:
            m = msgs + [{"role": "user", "content": Q.format(sentence=r["sentence"])}]
            tpl = requests.post(f"{a.bolt}/apply-template", json={"messages": m}).json()["prompt"]
            o = requests.post(f"{a.bolt}/completion", json={"prompt": tpl + '{"verdict": "', "n_predict": 1, "n_probs": 30,
                                                            "temperature": 0, "cache_prompt": True}).json()
            if "completion_probabilities" not in o:
                miss += 1; continue
            p = {"sup": 0.0, "con": 0.0, "uns": 0.0}
            for t in o["completion_probabilities"][0].get("top_logprobs", []):
                s = t["token"].strip().lower()
                for kk in p:
                    if len(s) >= 2 and (kk.startswith(s) or s.startswith(kk)):
                        p[kk] += 2.718281828 ** t["logprob"]
            tot = sum(p.values())
            res.append(dict(set=d, id=sid, verdict=r["verdict"], score=p["con"] / tot if tot else 0.0))
    print(d, "scored", sum(x["set"] == d for x in res), "of", len(rows), "errors", miss, flush=True)
rep = {}
for d in ("msdev", "q12", "ali20", "all"):
    R = [x for x in res if d in ("all", x["set"])]
    c = [x["score"] for x in R if x["verdict"] == "contradicted"]
    rep[d] = dict(n=len(R), n_contr=len(c), auc_vs_sup=round(auc(c, [x["score"] for x in R if x["verdict"] == "supported"]), 3))
    print(d, rep[d], flush=True)
print("GATE", "PASS" if rep["all"]["auc_vs_sup"] >= 0.75 else "FAIL")
json.dump(dict(report=rep, rows=res), open(a.out, "w"), ensure_ascii=False, indent=1)
