"""2026-11-14 round-4 candidate 2 gate: can Bolt itself flag its contradicted sentences?
For bolt32T24 n32k dev outputs (q38 verdicts in reports/v5_contr/bolt32T24-n32k-{set}-s{seed}.json), give Bolt the SAME excerpt +
prompt as the q38 judge (eval/judge_prose_tx.py), force the answer prefix '{"verdict": "' and read the first-token probabilities.
score = P(contradicted) / (P(supported)+P(contradicted)+P(unsupported)). AUC contradicted vs supported (and vs rest). Gate: AUC >= 0.75.
Usage: v5_selfcheck_auc.py [--bolt http://127.0.0.1:8799] [--seeds 1] [--out reports/v5_selfcheck_auc.json]
"""
import argparse, json, os, sys
from concurrent.futures import ThreadPoolExecutor
import requests
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval"))
import judge_prose_tx as J  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--bolt", default="http://127.0.0.1:8799"); ap.add_argument("--seeds", default="1")
ap.add_argument("--out", default="reports/v5_selfcheck_auc.json"); ap.add_argument("--par", type=int, default=4)
ap.add_argument("--span", default="", help="BEFORE,AFTER seconds override of the judge excerpt window (default judge 30,150)")
a = ap.parse_args()
if a.span:
    J.SPAN_BEFORE, J.SPAN_AFTER = map(int, a.span.split(","))
TR = {"msdev": "data/moneyshow/transcripts", "q12": "data/v2/transcripts", "ali20": "data/alimeeting/transcripts"}
_lines = {}


def lines(dset, sid):
    k = (dset, sid)
    if k not in _lines:
        _lines[k] = [J.parse_line(x) for x in open(f"{TR[dset]}/{sid}.txt", encoding="utf-8").read().splitlines() if x.strip()]
    return _lines[k]


def score(job):
    dset, row = job
    ls = lines(dset, row["id"]); ex = J.excerpt(row["sentence"], ls) or J.retrieve(row["sentence"], ls)
    tpl = requests.post(f"{a.bolt}/apply-template", json={"messages": [{"role": "user", "content": J.PROMPT.format(excerpt=ex, sentence=row["sentence"])}]}).json()["prompt"]
    o = requests.post(f"{a.bolt}/completion", json={"prompt": tpl + '{"verdict": "', "n_predict": 1, "n_probs": 30, "temperature": 0}).json()
    p = {"sup": 0.0, "con": 0.0, "uns": 0.0}
    if "completion_probabilities" not in o:
        return dict(set=dset, id=row["id"], verdict=row["verdict"], p=None, score=None, err=str(o)[:300])
    cp = o["completion_probabilities"][0]
    for t in cp.get("top_probs") or cp.get("top_logprobs") or cp.get("probs") or []:
        s = (t.get("token") or t.get("tok_str") or "").strip().lower()
        t["prob"] = t["prob"] if "prob" in t else 2.718281828 ** t["logprob"]
        for k in p:
            if s and (k.startswith(s) or s.startswith(k)) and len(s) >= 2:
                p[k] += t["prob"]
    tot = sum(p.values())
    return dict(set=dset, id=row["id"], verdict=row["verdict"], p=p, score=p["con"] / tot if tot else 0.5)


def auc(pos, neg):
    if not pos or not neg:
        return float("nan")
    return sum((x > y) + 0.5 * (x == y) for x in pos for y in neg) / (len(pos) * len(neg))


jobs = []
for d in TR:
    for s in a.seeds.split(","):
        for r in json.load(open(f"reports/v5_contr/bolt32T24-n32k-{d}-s{s}.json"))["rows"]:
            if r["verdict"] in ("supported", "contradicted", "unsupported"):
                jobs.append((d, r))
with ThreadPoolExecutor(a.par) as ex:
    res = list(ex.map(score, jobs))
err = [x for x in res if x["score"] is None]
print(f"errors {len(err)}/{len(res)}", err[0]["err"] if err else "", flush=True)
res = [x for x in res if x["score"] is not None]
rep = {}
for d in list(TR) + ["all"]:
    R = [x for x in res if d in ("all", x["set"])]
    c = [x["score"] for x in R if x["verdict"] == "contradicted"]
    rep[d] = dict(n=len(R), n_contr=len(c), auc_vs_sup=auc(c, [x["score"] for x in R if x["verdict"] == "supported"]),
                  auc_vs_rest=auc(c, [x["score"] for x in R if x["verdict"] != "contradicted"]))
    print(d, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rep[d].items()}, flush=True)
print("GATE", "PASS" if rep["all"]["auc_vs_sup"] >= 0.75 else "FAIL")
json.dump(dict(report=rep, rows=res), open(a.out, "w"), ensure_ascii=False, indent=1)
