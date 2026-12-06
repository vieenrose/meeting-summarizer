"""2026-11-13 v5 gate G0 (reviewer): can Bolt itself fix its contradicted sentences?
For contradicted sentences of its own pool32 summaries (rows of data/v5/pairs_repair32.jsonl, rejected = own output), prefix =
prompt + own output up to that sentence; sample K one-sentence continuations at T 1.0 from Bolt (llama-server), judge each with
q38 (same prompt/excerpt as eval/judge_prose_tx.py). G0 passes if >= 40 % of sentences get >= 1 supported alternative.
Writes sentence-level pair candidates for the next step.
Usage: v5_sent_g0.py OUT.jsonl [--n 60] [--k 8] [--bolt http://127.0.0.1:8796] [--judge http://127.0.0.1:8791/v1]
"""
import argparse, json, os, random, re, sys
from concurrent.futures import ThreadPoolExecutor
import requests
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval"))
import judge_prose_tx as J  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--n", type=int, default=60); ap.add_argument("--k", type=int, default=8)
ap.add_argument("--bolt", default="http://127.0.0.1:8796"); ap.add_argument("--judge", default="http://127.0.0.1:8791/v1"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--par", type=int, default=1); ap.add_argument("--other-seeds", action="store_true", help="use pool32 seeds other than the pair row seed (more data)")
a = ap.parse_args(); random.seed(a.seed)
chat = J.client(a.judge, "q38", 300)
norm = lambda s: re.sub(r"\s+", "", s)

cands = []
for l in open("data/v5/pairs_repair32.jsonl"):
    r = json.loads(l)
    if r["dom"] not in ("moneyshow", "aishell4", "alimeeting"):
        continue
    for s in ([x for x in (1, 2, 3, 4) if x != r["seeds"][1]] if a.other_seeds else [r["seeds"][1]]):
        pc = f"reports/v5_contr/pool32-{r['dom']}-s{s}.json"
        if a.other_seeds:
            o = json.load(open(f"runs/v5parts/pool32-{r['dom']}-s{s}/{r['session']}.json")); r = dict(r, rejected=o["plan"] + "\n\n" + o["prose"])
        bad = [x["sentence"] for x in json.load(open(pc))["rows"] if x["id"] == r["session"] and x["verdict"] == "contradicted"]
        for b in bad:
            cands.append((r, b))
random.shuffle(cands); cands = cands[:a.n]

def locate(text, sent):
    tail = norm(sent)[-12:]
    flat, idx = [], []
    for i, ch in enumerate(text):
        if not ch.isspace():
            flat.append(ch); idx.append(i)
    j = "".join(flat).find(tail)
    if j < 0:
        return None
    end = idx[j + len(tail) - 1] + 1
    st = max(text.rfind("。", 0, end - 1), text.rfind("\n", 0, end - 1)) + 1
    return st, end

def judge(sid, dom, sent):
    tx = open(f"data/v5/n32k/{dom}/transcripts/{sid}.txt", encoding="utf-8").read().splitlines()
    lines = [J.parse_line(x) for x in tx if x.strip()]
    ex = J.excerpt(sent, lines) or J.retrieve(sent, lines)
    for _ in range(3):
        rep = chat([{"role": "user", "content": J.PROMPT.format(excerpt=ex, sentence=sent)}])
        f = re.findall(r"\{[^{}]*\"verdict\"[^{}]*\}", rep)
        try:
            return json.loads(f[-1])["verdict"]
        except Exception:
            pass
    return "unparsed"

def one(c):
    r, bad = c; loc = locate(r["rejected"], bad)
    if not loc:
        return None
    st, en = loc; prefix = r["rejected"][:st]; rej = r["rejected"][st:en]
    tpl = requests.post(f"{a.bolt}/apply-template", json={"messages": r["prompt"]}).json()["prompt"]
    alts = []
    for k in range(a.k):
        o = requests.post(f"{a.bolt}/completion", json={"prompt": tpl + prefix, "n_predict": 160, "temperature": 1.0, "seed": 1000 + k,
                                                         "stop": ["。", "\n"], "cache_prompt": True}).json()
        t = o["content"].strip()
        if t and len(t) >= 6:
            alts.append(t + ("。" if o.get("stopping_word") == "。" else ""))
    alts = list(dict.fromkeys(alts))
    vs = [judge(r["session"], r["dom"], x) for x in alts]
    return dict(session=r["session"], dom=r["dom"], prompt=r["prompt"], prefix=prefix, rejected=rej, alts=alts, verdicts=vs)

res = []
with open(a.out, "w", encoding="utf-8") as f, ThreadPoolExecutor(a.par) as ex:
    for x in ex.map(one, cands):
        if x:
            res.append(x); f.write(json.dumps(x, ensure_ascii=False) + "\n"); f.flush()
ok = sum("supported" in x["verdicts"] for x in res); sup = sum(v == "supported" for x in res for v in x["verdicts"]); tot = sum(len(x["verdicts"]) for x in res)
print(f"G0: sentences {len(res)} with >=1 supported alt {ok} ({ok / max(1, len(res)):.0%}) | alt verdicts supported {sup}/{tot} | gate {'PASS' if ok >= 0.4 * len(res) else 'FAIL'}")
