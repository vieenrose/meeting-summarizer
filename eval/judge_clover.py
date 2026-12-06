"""2026-11-05: Clover-35B-A3B-Preview on the judge_bake 300 sentences, same prompt and excerpt, local llama-server.
Usage: judge_clover.py <label> <think|nothink> <max_tokens> <workers> <url> [<url>...]. Output: reports/judge_bake/<label>.json + one line in clover_summary.txt."""
import itertools, json, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
sys.path[:0] = ["eval"]
import judge_prose_tx as J

label, mode, max_tokens, workers, urls = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5:]
TX = "data/synth_dev/tx_all"; OUT = "reports/judge_bake"; V = ("supported", "contradicted", "unsupported")
rows = json.load(open(f"{OUT}/qwen3.8-flash.json", encoding="utf-8"))  # same sample, same order as judge_bake.py
lines = {}
def excerpt(r):
    L = lines.setdefault(r["id"], [J.parse_line(l) for l in open(f"{TX}/{r['id']}.txt", encoding="utf-8").read().splitlines() if l.strip()])
    return J.excerpt(r["sentence"], L) or J.retrieve(r["sentence"], L)
pool = itertools.cycle(urls)

def one(r):
    body = {"model": "q38", "messages": [{"role": "user", "content": J.PROMPT.format(excerpt=excerpt(r), sentence=r["sentence"])}], "max_tokens": max_tokens, "temperature": 0, "top_k": 1,
            "chat_template_kwargs": {"enable_thinking": mode == "think"}}
    req = urllib.request.Request(next(pool) + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); text, u, tm = "", {}, {}
    try:
        d = json.load(urllib.request.urlopen(req, timeout=1800)); text = d["choices"][0]["message"].get("content") or ""; u = d.get("usage", {}); tm = d.get("timings", {})
    except Exception as e:
        print("error", str(e)[:160], flush=True)
    v = "unparsed"
    for m in reversed(re.findall(r"\{[^{}]*\"verdict\"[^{}]*\}", text)):
        try:
            v = json.loads(m).get("verdict"); break
        except json.JSONDecodeError:
            pass
    return dict(id=r["id"], sentence=r["sentence"], haiku=r["haiku"], verdict=v if v in V else "unparsed", sec=round(time.time() - t0, 1), usage=u, timings=tm, text=text[-300:])

t0 = time.time(); res = list(ThreadPoolExecutor(workers).map(one, rows)); wall = time.time() - t0
json.dump(res, open(f"{OUT}/{label}.json", "w", encoding="utf-8"), ensure_ascii=False)
ok = [x for x in res if x["verdict"] in V]; n = max(1, len(ok))
agree = sum(x["verdict"] == x["haiku"] for x in ok) / n
pe = sum(sum(x["verdict"] == k for x in ok) * sum(x["haiku"] == k for x in ok) for k in V) / n ** 2
tp = sum(x["verdict"] == x["haiku"] == "contradicted" for x in ok); pred = sum(x["verdict"] == "contradicted" for x in ok); gold = sum(x["haiku"] == "contradicted" for x in ok)
ptok = sum(x["usage"].get("prompt_tokens", 0) for x in res) / len(res); ctok = sum(x["usage"].get("completion_tokens", 0) for x in res) / len(res)
s = (f"{label:22s} n={len(ok):3d} bad={len(res)-len(ok):3d} agree={agree:.2f} kappa={(agree-pe)/max(1e-9,1-pe):.2f} contr%={100*pred/n:4.1f} (haiku {100*gold/n:4.1f}) "
     f"contrR={tp/max(1,gold):.2f} contrP={tp/max(1,pred):.2f} wall={wall:.0f}s sent/s={len(res)/wall:.2f} ->120k={120000/(len(res)/wall)/3600:.1f}h prompt={ptok:.0f} completion={ctok:.0f}")
print(s, flush=True); open(f"{OUT}/clover_summary.txt", "a", encoding="utf-8").write(s + "\n")
