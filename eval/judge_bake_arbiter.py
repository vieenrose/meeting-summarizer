"""Blind Sonnet arbitration of a sample of sentences where Qwen3.8-Flash or beam-free disagree with the Haiku CLI judge."""
import collections, json, random, re, sys
from concurrent.futures import ThreadPoolExecutor
sys.path[:0] = ["eval", "scripts"]
import judge_prose_tx as J
from haiku_chat import client
TX = "data/synth_dev/tx_all"; V = ("supported", "contradicted", "unsupported")
q = json.load(open("reports/judge_bake/qwen3.8-flash.json", encoding="utf-8")); b = json.load(open("reports/judge_bake/beam-free.json", encoding="utf-8"))
cases = [dict(x, qwen=x["verdict"], beam=y["verdict"]) for x, y in zip(q, b) if x["verdict"] != x["haiku"] or y["verdict"] != x["haiku"]]
random.Random(1).shuffle(cases); cases = cases[:40]
chat = client("sonnet", "sonnet", 300)
def one(c):
    L = [J.parse_line(l) for l in open(f"{TX}/{c['id']}.txt", encoding="utf-8").read().splitlines() if l.strip()]
    ex = J.excerpt(c["sentence"], L) or J.retrieve(c["sentence"], L)
    for _ in range(3):
        m = re.findall(r"\{[^{}]*\"verdict\"[^{}]*\}", chat([{"role": "user", "content": J.PROMPT.format(excerpt=ex, sentence=c["sentence"])}]))
        try:
            v = json.loads(m[-1])
            if v.get("verdict") in V: return dict(id=c["id"], sentence=c["sentence"], haiku=c["haiku"], qwen=c["qwen"], beam=c["beam"], sonnet=v["verdict"], why=v.get("why"))
        except (IndexError, json.JSONDecodeError): pass
    return dict(c, sonnet="unparsed")
R = list(ThreadPoolExecutor(4).map(one, cases))
json.dump(R, open("reports/judge_bake/arbiter.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for k, f in (("qwen vs haiku", "qwen"), ("beam vs haiku", "beam")):
    D = [r for r in R if r[f] != r["haiku"] and r["sonnet"] in V]
    print(k, "disagree", len(D), "sonnet=candidate", sum(r["sonnet"] == r[f] for r in D), "sonnet=haiku", sum(r["sonnet"] == r["haiku"] for r in D), "neither", sum(r["sonnet"] not in (r[f], r["haiku"]) for r in D))
print("sonnet verdicts", collections.Counter(r["sonnet"] for r in R)); print("ARBITER DONE")
