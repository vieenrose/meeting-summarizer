"""2026-11-15 DPO pair filter: q38 judges each check+rewrite edit (orig and new) on the edit's own excerpt.
Keeps pair if orig contradicted and new supported (deletions: kept as 'del' rows, decided later).
Usage: v5_rwpairs_judge.py RW_DIR... [--out data/v5/rwpairs] (skips dirs already judged)
"""
import argparse, glob, json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval"))
import judge_prose_tx as J  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("dirs", nargs="+"); ap.add_argument("--out", default="data/v5/rwpairs")
ap.add_argument("--url", default="http://127.0.0.1:8791/v1"); ap.add_argument("--par", type=int, default=8)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
chat = J.client(a.url, "q38", 300)


def verdict(ex, s):
    for _ in range(3):
        f = re.findall(r"\{[^{}]*\"verdict\"[^{}]*\}", chat([{"role": "user", "content": J.PROMPT.format(excerpt=ex, sentence=s)}]))
        try:
            v = json.loads(f[-1])["verdict"]
            if v in ("supported", "contradicted", "unsupported"):
                return v
        except (IndexError, json.JSONDecodeError, KeyError):
            pass
    return "unparsed"


def one(job):
    part, e = job
    r = dict(part=part, orig=e["orig"], new=e["new"], v_orig=verdict(e["excerpt"], e["orig"]))
    r["v_new"] = verdict(e["excerpt"], e["new"]) if e["new"] else "deleted"
    return r


for d in a.dirs:
    out = f"{a.out}/{os.path.basename(d.rstrip('/'))}.jsonl"
    if os.path.exists(out):
        continue
    jobs = [(os.path.basename(p)[:-5], e) for p in sorted(glob.glob(f"{d}/*.json")) for e in json.load(open(p)).get("edits", [])]
    rows = list(ThreadPoolExecutor(a.par).map(one, jobs))
    with open(out + ".tmp", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.rename(out + ".tmp", out)
    n = len(rows); good = sum(r["v_orig"] == "contradicted" and r["v_new"] == "supported" for r in rows)
    print(f"{os.path.basename(out)} edits {n} orig_contr {sum(r['v_orig'] == 'contradicted' for r in rows)} "
          f"new_sup {sum(r['v_new'] == 'supported' for r in rows)} pairs {good} deleted {sum(r['v_new'] == 'deleted' for r in rows)}", flush=True)
