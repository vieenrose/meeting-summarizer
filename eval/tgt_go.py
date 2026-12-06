"""2026-11-11 Spark target building on OpenCode Go (deepseek-v4.1-flash; q38 is capped at 16k context).
RD + plan prompt of onepass_summary.py, plus the budgeted fact list from the pool questionnaire (--facts).
Usage: tgt_go.py SPLIT TRANSCRIPTS QA_DIR OUT [--parallel 16]"""
import argparse, json, os, re, sys, time, threading
import requests
from concurrent.futures import ThreadPoolExecutor

src = open(os.path.join(os.path.dirname(__file__), "onepass_summary.py")).read()
exec(src[:src.index("ap = argparse.ArgumentParser")])   # prompts, rd_len, fact_list, split_plan

ap = argparse.ArgumentParser(); ap.add_argument("split"); ap.add_argument("transcripts"); ap.add_argument("qa"); ap.add_argument("out")
ap.add_argument("--parallel", type=int, default=16); ap.add_argument("--model", default="deepseek-v4.1-flash"); ap.add_argument("--url", default="https://opencode.ai/inference/go/openai/v1/chat/completions")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
KEY = open(os.path.expanduser("~/.secrets/opencode_key")).read().strip(); LOCK = threading.Lock()


def one(sid):
    o = os.path.join(a.out, sid + ".json")
    if os.path.exists(o):
        return
    tx = open(os.path.join(a.transcripts, sid + ".txt")).read()
    msg = PROMPT_PROSE_RD_PLAN.format(tx=tx, len=rd_len(tx))
    fl = fact_list(os.path.join(a.qa, sid + ".json"), rd_len(tx))
    if fl:
        msg = msg.replace("\n\n逐字稿：", "\n" + fl + "\n\n逐字稿：", 1)
    hi = int(rd_len(tx).split()[-1])
    msg = msg.replace("\n\n逐字稿：", f"\n- 硬性限制：主題最多 6 個（不含「決定」「待辦」），全文不超過 {hi} 字；超過就合併主題、刪去次要細節。\n\n逐字稿：", 1)
    t0 = time.time()
    for k in range(4):
        try:
            r = requests.post(a.url,
                              json={"model": a.model, "messages": [{"role": "user", "content": msg}], "temperature": 0.2, "max_tokens": 6000, "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}},
                              headers={"Authorization": "Bearer " + KEY, "User-Agent": "tgt-go/1.0", "x-opencode-session": f"tgt-go-{os.getpid()}"}, timeout=900)
            if r.status_code == 400:
                print(sid, "SKIP", r.text[:120], flush=True); return
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(20 * (k + 1)); continue
            j = r.json(); text = j["choices"][0]["message"]["content"] or ""
            with LOCK:
                open(a.out.rstrip("/") + ".usage.jsonl", "a").write(json.dumps({"sid": sid, "usage": j.get("usage")}) + "\n")
            break
        except Exception as e:
            print(sid, "retry", e, flush=True); time.sleep(20)
    else:
        print(sid, "FAILED", flush=True); return
    plan, prose = split_plan(text)
    if not prose.strip():
        print(sid, "EMPTY", flush=True); return
    json.dump({"prose": prose, "plan": plan, "facts": fl, "wall": time.time() - t0}, open(o, "w"), ensure_ascii=False)
    print(sid, f"{time.time()-t0:.0f}s {len(prose)}c", flush=True)


with ThreadPoolExecutor(a.parallel) as ex:
    list(ex.map(one, json.load(open(a.split))["heldout"]))
