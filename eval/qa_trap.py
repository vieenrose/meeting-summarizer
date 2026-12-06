"""2026-11-11 user: add questions about something the transcript does NOT say; the right choice is E (not told / unknown). A summary that invents the
detail makes the answerer pick A-D -> counted as a false answer. Per slice q38 writes PER trap questions (a natural detail of the topic that is absent)
with 4 plausible options; gate: every slice of the transcript is asked whether it answers the question, any yes drops it.
Adds the items (trap: true, key E) to the multiple-choice files in place. Usage: qa_trap.py MCQ_DIR TRANSCRIPTS [--per 1]"""
import argparse, json, os, re, requests
from concurrent.futures import ThreadPoolExecutor
ap = argparse.ArgumentParser(); ap.add_argument("mcq"); ap.add_argument("tr"); ap.add_argument("--per", type=int, default=1); ap.add_argument("--parallel", type=int, default=3)
a = ap.parse_args(); URL = "http://127.0.0.1:8791/v1"; E = "摘要未提及"
sec = lambda t: sum(int(x) * 60 ** i for i, x in enumerate(reversed(t.split(":")))); TS = re.compile(r"^\[(\d+(?::\d+)+)\]")
PT = """下面是一段會議逐字稿。請寫 {k} 題「陷阱題」：題目問的是與這段討論主題密切相關、聽起來很自然的具體細節（例如確切金額、日期、負責人、表決結果、數量、比例），但這段逐字稿中完全沒有說出這個細節。
- 題目必須具體，並點明所指的主題或對象；不要問逐字稿中有答案的事。
- 每題附 4 個看起來合理、彼此不同的具體選項。
只輸出 JSON 陣列：[{{"q": "...", "options": ["...", "...", "...", "..."]}}]

逐字稿：
{t}"""
PV = """下面是一段會議逐字稿與幾個問題。請判斷這段逐字稿是否明確提供了每個問題的答案（包含可由原文直接得出的答案）。有就寫 1，沒有就寫 0。
只輸出 JSON 陣列，每題一個數字，順序相同。

逐字稿：
{t}

問題：
{q}"""


def ask(p, mt=2000):
    r = requests.post(URL + "/chat/completions", json={"model": "q38", "messages": [{"role": "user", "content": p}], "temperature": 0, "max_tokens": mt, "chat_template_kwargs": {"enable_thinking": False}}, timeout=3600).json()
    t = r["choices"][0]["message"].get("content") or "" if "choices" in r else ""; m = re.search(r"\[.*\]", t, re.S)
    try: return json.loads(m.group(0)) if m else []
    except Exception: return []


def one(f):
    d = json.load(open(f"{a.mcq}/{f}", encoding="utf-8"))
    if d.get("traps_v") == 2: return -1
    lines = [l for l in open(f"{a.tr}/{d['id']}.txt", encoding="utf-8").read().split("\n") if TS.match(l)]; ts = [sec(TS.match(l).group(1)) for l in lines]
    t0, sp = min(ts), max(1, max(ts) - min(ts) + 1); S = d["slices"]; sl = [[l for l, t in zip(lines, ts) if (t - t0) * S // sp == i] for i in range(S)]; tr = []
    for i, x in enumerate(sl):
        if not x: continue
        for y in ask(PT.format(k=a.per, t="\n".join(x))):
            if isinstance(y, dict) and isinstance(y.get("q"), str) and isinstance(y.get("options"), list) and len({str(o).strip() for o in y["options"]}) == 4:
                tr.append({"q": y["q"], "options": [str(o).strip() for o in y["options"]] + [E], "key": "E", "slice": i, "trap": True})
    seen = set(); tr = [y for y in tr if not (y["q"] in seen or seen.add(y["q"]))]; n0 = len(tr); bad = set(); V = 6
    for x in sl:   # the detail must be absent from the WHOLE transcript, not only from its own slice; 16 questions in one call came back with the wrong length
        if not x: continue
        for k in range(0, len(tr), V):
            ix = [i for i in range(k, min(k + V, len(tr))) if i not in bad]
            if not ix: continue
            for _ in range(2):
                v = ask(PV.format(t="\n".join(x), q="\n".join(f"{j + 1}. {tr[i]['q']}" for j, i in enumerate(ix))), 300)
                if len(v) == len(ix): break
            bad |= set(ix) if len(v) != len(ix) else {i for i, z in zip(ix, v) if z != 0}   # unverified -> dropped
    tr = [y for i, y in enumerate(tr) if i not in bad]
    d["questions"] = sorted([q for q in d["questions"] if not q.get("trap")] + tr, key=lambda q: q["slice"]); d["traps_written"] = n0; d["traps_v"] = 2; d["traps"] = len(tr)
    json.dump(d, open(f"{a.mcq}/{f}", "w", encoding="utf-8"), ensure_ascii=False, indent=1); return len(tr)


with ThreadPoolExecutor(a.parallel) as ex: print(a.mcq, "traps/session", list(ex.map(one, sorted(os.listdir(a.mcq)))))
