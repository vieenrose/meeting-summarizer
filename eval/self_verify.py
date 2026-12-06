#!/usr/bin/env python3
"""2026-11-16 S2 gate 1: can Bolt verify its own sentences against the part transcript?
For each judged sentence (q38 rows of judge_prose_tx), ask Bolt (transcript first -> prefix cache, sentence last)
whether the sentence is consistent; score = P(否). Report AUC vs q38 labels and the deletion trade-off.
usage: self_verify.py JUDGE_JSON TRANSCRIPT_DIR OUT_JSONL --url http://127.0.0.1:8798/v1 [--parallel 4] [--max-parts N]
"""
import argparse, json, math, os, re, collections, concurrent.futures as cf, requests

P = ("以下是一段會議逐字稿，以及根據它寫的摘要中的一句話。\n\n<逐字稿>\n{tx}\n</逐字稿>\n\n"
     "<句子>\n{s}\n</句子>\n\n這句話的內容（包括誰說的、對象、數字、結果）是否完全符合逐字稿？只回答「是」或「否」。")


def ask(url, tx, s):
    r = requests.post(url + "/chat/completions", json={
        "model": "bolt", "messages": [{"role": "user", "content": P.format(tx=tx, s=s)}],
        "max_tokens": 1, "temperature": 0, "logprobs": True, "top_logprobs": 20, "cache_prompt": True}, timeout=600).json()
    tops = r["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    py = sum(math.exp(t["logprob"]) for t in tops if t["token"].strip().startswith("是"))
    pn = sum(math.exp(t["logprob"]) for t in tops if t["token"].strip().startswith("否"))
    return pn / (py + pn) if py + pn > 0 else 0.5, py + pn


def auc(pos, neg):
    if not pos or not neg: return float("nan")
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    # rank-sum with ties
    ranks, i = {}, 0
    vals = [v for v, _ in allv]
    r = [0.0] * len(allv)
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and vals[j + 1] == vals[i]: j += 1
        for k in range(i, j + 1): r[k] = (i + j) / 2 + 1
        i = j + 1
    rp = sum(r[k] for k in range(len(allv)) if allv[k][1] == 1)
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("judge"); a.add_argument("txdir"); a.add_argument("out")
    a.add_argument("--url", default="http://127.0.0.1:8798/v1"); a.add_argument("--parallel", type=int, default=4)
    a.add_argument("--max-parts", type=int, default=0)
    x = a.parse_args()
    rows = [r for r in json.load(open(x.judge))["rows"] if r["verdict"] in ("supported", "contradicted", "unsupported")]
    by = collections.defaultdict(list)
    for r in rows: by[r["id"]].append(r)
    ids = sorted(by)[: x.max_parts or None]
    done = set()
    if os.path.exists(x.out):
        for l in open(x.out): done.add(json.loads(l)["id"])

    def part(pid):
        tx = open(os.path.join(x.txdir, pid + ".txt")).read()
        res = []
        for r in by[pid]:
            s = re.sub(r"^#+\s*", "", r["sentence"]).strip()
            p, mass = ask(x.url, tx, s)
            res.append({"id": pid, "sentence": r["sentence"], "verdict": r["verdict"], "p_no": p, "mass": mass})
        return res

    with open(x.out, "a") as f, cf.ThreadPoolExecutor(x.parallel) as ex:
        for res in ex.map(part, [i for i in ids if i not in done]):
            for r in res: f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
    report(x.out)


def report(path):
    R = [json.loads(l) for l in open(path)]
    sup = [r["p_no"] for r in R if r["verdict"] == "supported"]
    con = [r["p_no"] for r in R if r["verdict"] == "contradicted"]
    uns = [r["p_no"] for r in R if r["verdict"] == "unsupported"]
    n = len(R); c0 = len(con) / n
    print(f"{path}: n={n} contr {c0:.1%} unsup {len(uns)/n:.1%} | AUC contr-vs-sup {auc(con, sup):.3f} "
          f"bad-vs-sup {auc(con + uns, sup):.3f} | mean mass {sum(r['mass'] for r in R)/n:.2f}")
    for t in (0.3, 0.5, 0.7, 0.9):
        keep = [r for r in R if r["p_no"] < t]
        if not keep: continue
        kc = sum(r["verdict"] == "contradicted" for r in keep)
        print(f"  thr {t}: keep {len(keep)/n:.0%} | contr removed {1-kc/max(1,len(con)):.0%} sup removed "
              f"{1-sum(r['verdict']=='supported' for r in keep)/max(1,len(sup)):.0%} | contr share after {kc/len(keep):.1%}")


if __name__ == "__main__":
    main()
