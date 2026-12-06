"""2026-11-05: can a cheaper OpenCode Go model replace the Haiku CLI judge? Re-judges a sample of sentences Haiku already judged (synthetic dev + public
COSCUP only, never private meetings) with the exact judge_prose_tx prompt and excerpt. Output: reports/judge_bake/<model>.json, reports/judge_bake/summary.txt."""
import collections, json, os, random, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
sys.path[:0] = ["eval", "scripts"]
import judge_prose_tx as J
import synth_meeting as S
from types import SimpleNamespace as NS

TX = "data/synth_dev/tx_all"; N = 300; BUDGET = 1.5; OUT = "reports/judge_bake"
FILES = ["reports/synthdev/tx_zs-syn-s1.json", "reports/synthdev/tx_p500f1-syn-s1.json", "reports/synthdev/tx_zs-cos-s1.json", "reports/synthdev/tx_p500f1-cos-s1.json"]
S.GO_MODELS.update({"claude-haiku-5-5": ("messages", {"thinking": {"type": "disabled"}})})
S.GO_NO_TEMPERATURE.add("claude-haiku-5-5")
S.GO_MODELS.setdefault("mimo-v2.5", ("chat", S.OFF))
ARMS = sys.argv[1:] or ["beam-free", "deepseek-v4.1-flash", "mimo-v2.6-flash", "glm-5.3-flash", "qwen3.8-flash", "gpt-6-luna", "claude-haiku-5-5"]
V = ("supported", "contradicted", "unsupported")

rows = []
for f in FILES:
    rows += [r for r in json.load(open(f, encoding="utf-8"))["rows"] if r["verdict"] in V]
random.Random(0).shuffle(rows); rows = rows[:N]
lines = {}
def excerpt(r):
    L = lines.setdefault(r["id"], [J.parse_line(l) for l in open(f"{TX}/{r['id']}.txt", encoding="utf-8").read().splitlines() if l.strip()])
    return J.excerpt(r["sentence"], L) or J.retrieve(r["sentence"], L)
for r in rows: r["excerpt"] = excerpt(r)
spent = 0.0; lock = threading.Lock()

def one(model, r):
    global spent
    a = NS(model=model); t0 = time.time(); text, usage, v = "", {}, "unparsed"
    for _ in range(3):
        if spent > BUDGET: return dict(id=r["id"], verdict="skipped", haiku=r["verdict"])
        try:
            text, finish, usage = S.go_chat(a, J.PROMPT.format(excerpt=r["excerpt"], sentence=r["sentence"]), 400, 0.0)
        except (ValueError, KeyError, TypeError) as e:
            text, usage = "", {}; print(model, "error", str(e)[:160], flush=True)
        al = (usage.get("opencode") or {}).get("allowance", 0)
        with lock: spent += al
        m = re.findall(r"\{[^{}]*\"verdict\"[^{}]*\}", text)
        try:
            v = json.loads(m[-1]).get("verdict")
            if v in V: break
        except (IndexError, json.JSONDecodeError):
            pass
        v = "unparsed"
    return dict(id=r["id"], sentence=r["sentence"], haiku=r["verdict"], verdict=v, sec=round(time.time() - t0, 1), allowance=al, usage=usage)

def report(model, res):
    ok = [x for x in res if x["verdict"] in V]; n = max(1, len(ok))
    agree = sum(x["verdict"] == x["haiku"] for x in ok) / n
    pe = sum(sum(x["verdict"] == k for x in ok) * sum(x["haiku"] == k for x in ok) for k in V) / n ** 2
    tp = sum(x["verdict"] == x["haiku"] == "contradicted" for x in ok); pred = sum(x["verdict"] == "contradicted" for x in ok); gold = sum(x["haiku"] == "contradicted" for x in ok)
    sup = sum(x["verdict"] == x["haiku"] == "supported" for x in ok); ps = sum(x["verdict"] == "supported" for x in ok); gs = sum(x["haiku"] == "supported" for x in ok)
    al = [x.get("allowance", 0) for x in ok]
    return (f"{model:22s} n={len(ok):3d} bad={len(res)-len(ok):3d} agree={agree:.2f} kappa={(agree-pe)/max(1e-9,1-pe):.2f} contr%={100*pred/n:4.1f} (haiku {100*gold/n:4.1f}) "
            f"contrR={tp/max(1,gold):.2f} contrP={tp/max(1,pred):.2f} supR={sup/max(1,gs):.2f} supP={sup/max(1,ps):.2f} allow/sent=${sum(al)/n:.5f} ->120k=${120000*sum(al)/n:.0f} sec={sum(x.get('sec',0) for x in ok)/n:.1f}")

c = collections.Counter(r["verdict"] for r in rows); out = [f"sample {len(rows)} {dict(c)} by id-prefix {collections.Counter(r['id'][:5] for r in rows)}"]
# Ceiling: Haiku CLI test-retest on the three retest files of the earlier dev.
same = tot = 0
for p in ("ali20", "msdev", "q12"):
    a = {(r["id"], r["sentence"]): r["verdict"] for r in json.load(open(f"reports/dev_500f/tx_p500f1-{p}-s1.json", encoding="utf-8"))["rows"]}
    for r in json.load(open(f"reports/dev_500f/retest_p500f1-{p}-s1.json", encoding="utf-8"))["rows"]:
        if a.get((r["id"], r["sentence"])) in V and r["verdict"] in V: tot += 1; same += a[(r["id"], r["sentence"])] == r["verdict"]
out.append(f"Haiku CLI test-retest agreement {same/max(1,tot):.2f} on {tot} sentences"); print("\n".join(out), flush=True)
def arm(m):
    res = list(ThreadPoolExecutor(6).map(lambda r: one(m, r), rows))
    json.dump(res, open(f"{OUT}/{m}.json", "w", encoding="utf-8"), ensure_ascii=False)
    s = report(m, res); print(s, f"| spent ${spent:.2f}", flush=True); return s
with ThreadPoolExecutor(len(ARMS)) as ex: out += list(ex.map(arm, ARMS))
out.append(f"total allowance ${spent:.2f}")
open(f"{OUT}/summary.txt" if len(sys.argv) < 2 else f"{OUT}/summary_extra.txt", "a" if len(sys.argv) > 1 else "w", encoding="utf-8").write("\n".join(out) + "\n"); print("BAKE DONE", flush=True)
