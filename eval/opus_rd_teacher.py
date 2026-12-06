"""2026-11-13 RD summaries from a Claude model through the claude CLI (teacher test: Opus 5.5 low effort vs q38 on the MCQ).
Same prompt and length rule as onepass_summary.py --prose-rd --rd-plan (no grammar: the shape is checked afterwards).
Usage: RD_LEN_A=800 RD_LEN_B=500 opus_rd_teacher.py SPLIT TRANSCRIPTS OUT [--model claude-opus-5-5] [--effort low] [--parallel 3]
Each output keeps cost and token usage; total cost printed at the end."""
import argparse, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
ap = argparse.ArgumentParser(); ap.add_argument("split"); ap.add_argument("transcripts"); ap.add_argument("out")
ap.add_argument("--model", default="claude-opus-5-5"); ap.add_argument("--effort", default="low"); ap.add_argument("--parallel", type=int, default=3)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
ns = {"__name__": "onepass_defs"}   # prompts + rd_len + split_plan of onepass_summary.py, without running its CLI
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "onepass_summary.py"), encoding="utf-8").read().split("\nap = argparse.ArgumentParser()")[0], ns)
CWD = os.path.expanduser("~/.cache/ms-tools/haiku_cwd")
CMD = ["claude", "-p", "--model", a.model, "--effort", a.effort, "--tools", "", "--mcp-config", "empty_mcp.json", "--strict-mcp-config",
       "--disable-slash-commands", "--setting-sources", "", "--no-session-persistence",
       "--system-prompt", "你是精確的繁體中文會議紀錄助理，嚴格依指示輸出。", "--output-format", "json"]
os.makedirs(a.out, exist_ok=True)


def one(sid):
    o = os.path.join(a.out, sid + ".json")
    if os.path.exists(o):
        return json.load(open(o)).get("cost", 0)
    tx = open(os.path.join(a.transcripts, sid + ".txt"), encoding="utf-8").read(); t0 = time.time()
    for _ in range(3):
        try:
            r = subprocess.run(CMD, input=ns["PROMPT_PROSE_RD_PLAN"].format(tx=tx, len=ns["rd_len"](tx)), capture_output=True, text=True, cwd=CWD, timeout=1200)
            j = json.loads(r.stdout)
        except (subprocess.TimeoutExpired, json.JSONDecodeError) as e:
            print(sid, "retry", type(e).__name__, flush=True); continue
        if j.get("is_error") or not j.get("result"):
            print(sid, "retry", str(j.get("result"))[:200], flush=True); continue
        plan, prose = ns["split_plan"](j["result"].strip())
        json.dump({"prose": prose, "plan": plan, "cost": j.get("total_cost_usd", 0), "usage": j.get("usage"), "model_usage": j.get("modelUsage"),
                   "wall": time.time() - t0}, open(o, "w"), ensure_ascii=False)
        print(sid, f"{time.time()-t0:.0f}s ${j.get('total_cost_usd', 0):.3f} chars {len(prose)}", flush=True)
        return j.get("total_cost_usd", 0)
    print(sid, "FAILED", flush=True); return 0


ids = json.load(open(a.split))["heldout"]; ids = ids[:a.limit] if a.limit else ids
with ThreadPoolExecutor(a.parallel) as ex:
    c = list(ex.map(one, ids))
print(f"total ${sum(c):.2f} for {len(ids)} meetings", flush=True)
