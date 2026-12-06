"""2026-11-12 the q38 thinking judge leaves a few sessions unparsed; re-score only those (symlinked subset of the QA dir) and patch the rows of the
score file in place (mcq_boot.py reads rows only; headline numbers of the file are NOT recomputed). Usage: mcq_fix_unparsed.py SCORE_JSON QA_DIR [tries]"""
import json, os, subprocess, sys, tempfile
f, qa = sys.argv[1:3]; tries = int(sys.argv[3]) if len(sys.argv) > 3 else 3
for _ in range(tries):
    d = json.load(open(f)); bad = [r["id"] for r in d["rows"] if r.get("unparsed")]
    if not bad: break
    t = tempfile.mkdtemp(dir=os.environ.get("CLAUDE_JOB_DIR", "/tmp") + "/tmp" if os.environ.get("CLAUDE_JOB_DIR") else None)
    for i in bad: os.symlink(os.path.abspath(f"{qa}/{i}.json"), f"{t}/{i}.json")
    subprocess.run(["python3", "eval/qa_score_mcq.py", t, d["candidate"], t + ".out.json", "--url", "http://127.0.0.1:8791/v1", "--model", "q38", "--parallel", "4"], env={**os.environ, "QA_THINK": "1"}, capture_output=True)
    new = {r["id"]: r for r in json.load(open(t + ".out.json"))["rows"] if "v" in r}
    d["rows"] = [new.get(r["id"], r) for r in d["rows"]]; d["unparsed"] = sum(1 for r in d["rows"] if r.get("unparsed")); json.dump(d, open(f, "w"), ensure_ascii=False)
print(f, "still unparsed", sum(1 for r in json.load(open(f))["rows"] if r.get("unparsed")))
