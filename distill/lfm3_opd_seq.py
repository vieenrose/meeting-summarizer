"""Cross-tokenizer on-policy distillation for LFM3 (sequence level): the student's own reading calls (traces from
eval/realtime_agent.py --dump-prompts on TRAIN sessions) are re-answered by the teacher (Gemma-4-31B on llama-server,
greedy, no thinking). Row = the student's exact prompt + the teacher's reply (loss on that reply). Token-level KD as in
distill/opd_teacher.py is impossible here: LFM3 and Gemma do not share a tokenizer. Held-out sessions are refused.
Output: rows jsonl (+ optional replay rows appended)."""
import argparse, glob, json, os, random, sys
from concurrent.futures import ThreadPoolExecutor
import requests
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from distill.lfm3_sft import heldout_sessions  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--traces", nargs="+", required=True)
ap.add_argument("--url", default="http://127.0.0.1:8751/v1")
ap.add_argument("--parallel", type=int, default=8)
ap.add_argument("--replay", help="jsonl rows to mix in")
ap.add_argument("--replay-n", type=int, default=120)
ap.add_argument("--out", required=True)
a = ap.parse_args()
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
bad = heldout_sessions(root)
calls = []
for d in a.traces:
    for f in sorted(glob.glob(f"{d}/*.json")):
        sid = os.path.basename(f)[:-5]
        assert sid not in bad, sid
        for t in json.load(open(f, encoding="utf-8"))["trace"]:
            if "prompt" in t and "reply" in t:
                calls.append((sid, t["prompt"], t["reply"]))
print(f"{len(calls)} reading calls from {len({c[0] for c in calls})} sessions", flush=True)


def one(c):
    sid, prompt, student = c
    for _ in range(3):
        try:
            j = requests.post(a.url + "/chat/completions", timeout=900, json={
                "model": "teacher", "messages": prompt, "max_tokens": 600, "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False}}).json()
            rep = j["choices"][0]["message"]["content"].strip()
            break
        except (KeyError, requests.RequestException, ValueError):
            rep = None
    if not rep or not rep.endswith("NEXT"):
        return None
    return {"session": sid, "messages": prompt + [{"role": "assistant", "content": rep}], "loss_turns": [len(prompt)],
            "kind": "opdseq", "same": rep == student.strip()}


rows = [r for r in ThreadPoolExecutor(a.parallel).map(one, calls) if r]
print(f"teacher rows {len(rows)}/{len(calls)}, identical to student {sum(r['same'] for r in rows)}", flush=True)
if a.replay:
    rep = [json.loads(l) for l in open(a.replay, encoding="utf-8")]
    rep = random.Random(0).sample(rep, min(a.replay_n, len(rep)))
    assert not ({r["session"] for r in rep} & bad)
    rows += rep
with open(a.out, "w", encoding="utf-8") as fo:
    for r in rows:
        fo.write(json.dumps(r, ensure_ascii=False) + "\n")
print("wrote", a.out, len(rows))
