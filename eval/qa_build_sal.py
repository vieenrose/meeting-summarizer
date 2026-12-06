"""2026-11-11 SALIENT variant (user: the detail questionnaire is too hard): ONE pass over the whole transcript, --per questions in total on what an attendee must remember (topics, decisions, actions/owners/deadlines, central numbers, conclusions). Same gates (ts present, verbatim quote, closed-book drop).
Original: user idea: content quality = a reader holding only the summary can answer a well-covering questionnaire about the transcript.
Builds the questionnaire: the transcript is cut into N equal-time slices, q38 writes K questions per slice, each with a short answer, the
timestamp and a verbatim quote. Code gates: timestamp inside the slice, quote found verbatim in the transcript. A closed-book pass then drops
questions the model answers correctly without any text (guessable). Usage: qa_build.py SPLIT TRANSCRIPTS OUT_DIR [--slices 8 --per 4]"""
import argparse, json, os, re, requests
from concurrent.futures import ThreadPoolExecutor
ap = argparse.ArgumentParser(); ap.add_argument("split"); ap.add_argument("tr"); ap.add_argument("out"); ap.add_argument("--slices", type=int, default=8); ap.add_argument("--per", type=int, default=4)
ap.add_argument("--url", default="http://127.0.0.1:8791/v1"); ap.add_argument("--model", default="q38"); ap.add_argument("--parallel", type=int, default=3); ap.add_argument("--reverse", action="store_true"); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--chunk-kb", type=int, default=0)   # 2026-11-16 test set: transcripts over the writer's context are cut in k consecutive parts, per/k questions each (0 = one pass, the dev recipe)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
import threading; LOCK = threading.Lock()
sec = lambda t: sum(int(x) * 60 ** i for i, x in enumerate(reversed(t.split(":")))); TS = re.compile(r"^\[(\d+(?::\d+)+)\]")
nz = lambda s: re.sub(r"\s", "", s)
PQ = """下面是一整場會議的逐字稿（語音辨識結果，可能有錯字）。請出 {k} 個問題，檢驗一份好的會議摘要是否寫出這場會議「最該記住的內容」。
- 只問一位與會者事後一定要記得的事：每個主要議題討論的結論、做出的決定、待辦事項（誰負責、期限）、反覆提到或作為結論的關鍵數字、主要理由或立場。
- 不要問只順口提過一次的細節、例子、寒暄或程序性發言；一份 1000 至 2000 字的好摘要應該能回答全部問題。
- 問題分布要涵蓋會議的開頭、中段與結尾，每個主要議題至少一題。
- 問題要能獨立讀懂（寫明主題，不用「他」「這個」），不提時間，也不能從常識猜到答案。
- 答案要簡短（最多 25 字）且必須在逐字稿中明確說出。
- quote 必須是逐字稿中一段逐字照抄的原文（8 至 40 字），足以證明答案；ts 是該行開頭的時間。
只輸出 JSON 陣列：[{{"q": "...", "a": "...", "ts": "分:秒", "quote": "..."}}]

逐字稿：
{t}"""
PB = """請不查任何資料，直接回答下列關於某場會議的問題。不知道就寫「不知道」，不要猜。只輸出 JSON 陣列，每題一個字串，順序相同。

{q}"""
PJ = """比對每一題的標準答案與作答。作答與標準答案意思相同（數字、對象一致）才算 1，否則 0。只輸出 JSON 陣列（0 或 1），順序相同。

{q}"""


def ask(p, mt=3000):
    if a.url == "go":   # 2026-11-11 user approved OpenCode Go for the pool questionnaires; chat-completions models with reasoning off, usage logged
        import time; t = ""
        for k in range(5):
            try:
                r = requests.post("https://opencode.ai/inference/go/openai/v1/chat/completions", json={"model": a.model, "messages": [{"role": "user", "content": p}], "temperature": 0, "max_tokens": mt, "reasoning_effort": os.environ.get("QA_GEN_EFFORT", "none")},
                                  headers={"Authorization": "Bearer " + open(os.path.expanduser("~/.secrets/opencode_key")).read().strip(), "User-Agent": "qa-build/1.0", "x-opencode-session": f"qa-build-{os.getpid()}"}, timeout=900)
                if r.status_code == 200:
                    r = r.json(); t = r["choices"][0]["message"].get("content") or ""
                    with LOCK: open(a.out.rstrip("/") + ".usage.jsonl", "a").write(json.dumps(r.get("usage", {})) + "\n")
                    break
                if r.status_code not in (429, 500, 502, 503, 504): print("go error", r.status_code, r.text[:200], flush=True); break
            except requests.RequestException: pass
            time.sleep(min(60, 5 * 2 ** k))
    else:
        r = requests.post(a.url + "/chat/completions", json={"model": a.model, "messages": [{"role": "user", "content": p}], "temperature": 0, "max_tokens": mt, "chat_template_kwargs": {"enable_thinking": False}}, timeout=3600).json()
        t = r["choices"][0]["message"].get("content") or "" if "choices" in r else ""
    m = re.search(r"\[.*\]", t, re.S)
    try: return json.loads(m.group(0)) if m else []
    except Exception: return []


def one(sid):
    o = f"{a.out}/{sid}.json"
    if os.path.exists(o): return sid, -1
    lines = [l for l in open(f"{a.tr}/{sid}.txt", encoding="utf-8").read().split("\n") if TS.match(l)]; ts = [sec(TS.match(l).group(1)) for l in lines]
    t0, sp = min(ts), max(1, max(ts) - min(ts) + 1); full = nz("".join(lines)); qs = []
    have = {TS.match(l).group(1): (t - t0) * a.slices // sp for l, t in zip(lines, ts)}
    k = max(1, -(-len("\n".join(lines).encode()) // (a.chunk_kb * 1000))) if a.chunk_kb else 1
    for c in range(k):
        for x in ask(PQ.format(k=-(-a.per // k), t="\n".join(lines[len(lines) * c // k: len(lines) * (c + 1) // k])), 32000):
            if isinstance(x, dict) and all(isinstance(x.get(k), str) and x[k] for k in ("q", "a", "ts", "quote")) and x["ts"].strip("[]") in have and len(nz(x["quote"])) >= 6 and nz(x["quote"]) in full:
                qs.append({"q": x["q"], "a": x["a"], "ts": x["ts"].strip("[]"), "quote": x["quote"], "slice": have[x["ts"].strip("[]")]})
    n0 = len(qs)
    if qs:
        b = ask(PB.format(q="\n".join(f"{i + 1}. {x['q']}" for i, x in enumerate(qs))), 4000)
        if len(b) == len(qs):
            j = ask(PJ.format(q="\n".join(f"{i + 1}. 標準答案：{x['a']}｜作答：{y}" for i, (x, y) in enumerate(zip(qs, b)))), 1500)
            if len(j) == len(qs): qs = [x for x, v in zip(qs, j) if v != 1]
    json.dump({"id": sid, "slices": a.slices, "written": n0, "questions": qs}, open(o, "w", encoding="utf-8"), ensure_ascii=False, indent=1); return sid, len(qs)


with ThreadPoolExecutor(a.parallel) as ex:
    ids = [x for x in json.load(open(a.split))["heldout"] if x != "usage"]; ids = ids[::-1] if a.reverse else ids
    r = [x for x in ex.map(one, ids[:a.limit] if a.limit else ids)]
print(a.out, "sessions", len(r), "questions/session", [n for _, n in r])
