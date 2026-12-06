import sys, json, urllib.request, pathlib
sys.path.insert(0, "/home/luigi/orca/workspaces/meeting-summarizer/v8-day1-eval-scrubber")
from eval.rag_prompt_v8 import build_title_prompt
from eval.title_rag_v8 import validate_title
D = pathlib.Path("/home/luigi/meeting-summarizer/data/v5/n32k")
files = (sorted((D/"msdev/transcripts").glob("*.txt"))[:8] + sorted((D/"ali20/transcripts").glob("*.txt"))[:4] + sorted((D/"q12/transcripts").glob("*.txt"))[:4])[:6]
def chat(url, prompt, max_tokens):
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=json.dumps({"model":"litert","messages":[{"role":"user","content":prompt}],"max_tokens":max_tokens,"temperature":0.0,"chat_template_kwargs":{"enable_thinking":False}}).encode(), headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req, timeout=600) as r: res = json.loads(r.read().decode())
    return res["choices"][0]["message"]["content"].strip()
ok=0
for p in files:
    tx = p.read_text(encoding="utf-8")
    spec = build_title_prompt(tx)
    pred = chat("http://127.0.0.1:8872", spec.prompt, 32)
    v = validate_title(pred, transcript=tx)
    ok += v.valid
    print(f"{p.stem}: valid={v.valid} fmt={v.format_reward} title={pred!r} viol={v.violations}", flush=True)
print(f"TITLE spot: {ok}/{len(files)} valid")
