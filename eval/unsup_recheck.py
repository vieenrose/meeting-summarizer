#!/usr/bin/env python3
"""2026-11-16 diagnosis of the "unsupported" verdicts (round 5 target, docs/v5-round5-plan.md §1).
The judge sees only [-30 s, +150 s] around the cited timestamp, and the RD grammar allows ONE citation per sentence: a sentence
that merges two facts 15 minutes apart is "unsupported" although both facts are in the meeting. This script splits the
unsupported units into
  elsewhere : supported once the excerpt also holds the transcript windows retrieved for each clause of the sentence
  invented  : still unsupported (or contradicted) with the wide excerpt
and re-judges the same units with the ORIGINAL excerpt (control = judge noise on a second call).
Same prompt and judge as eval/judge_prose_tx.py. Resumable (OUT.jsonl, key = report|id|sentence|mode).
Usage: unsup_recheck.py OUT.jsonl RUN-SET [RUN-SET ...] [--contr reports/v5_contr_lu] [--url ...] [--par 3] [--k 2] [--verdict unsupported]
  RUN-SET = report name prefix + ":" + set, e.g. ps3ncL-n32k:alilong (reports {run}-{set}-s?.json) or q38-s5:alilong:e4bOPD
"""
import argparse, collections, glob, json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judge_prose_tx as J  # noqa: E402
import wide_excerpt as W  # noqa: E402

TR = {"mslong": "data/v5long/transcripts", "alilong": "data/v5long/transcripts", "ivlong": "data/v5long/transcripts",
      "msdev": "data/moneyshow/transcripts", "q12": "data/v2/transcripts", "ali20": "data/alimeeting/transcripts",
      "dpivod": "data/v2/transcripts", "dpali": "data/alimeeting/transcripts", "dpa4": "data/aishell4/transcripts",
      "tms": "data/moneyshow/transcripts", "tivod": "data/v2/transcripts", "tali": "data/alimeeting/transcripts", "ta4": "data/aishell4/transcripts"}
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("runs", nargs="+"); ap.add_argument("--contr", default="reports/v5_contr_lu")
ap.add_argument("--url", default="http://127.0.0.1:8791/v1"); ap.add_argument("--par", type=int, default=3); ap.add_argument("--k", type=int, default=2)
ap.add_argument("--verdict", default="unsupported"); ap.add_argument("--report-only", action="store_true")
ap.add_argument("--members", default="data/v5long/members.json", help="packed transcripts: retrieval restricted to the member meeting of the cited timestamp")
ap.add_argument("--modes", default="wide,narrow"); a = ap.parse_args()
chat = J.client(a.url, "q38", 300); LINES = {}; MEM = json.load(open(a.members)) if os.path.exists(a.members) else {}


def lines_of(st, sid):
    if (st, sid) not in LINES:
        LINES[(st, sid)] = [J.parse_line(l) for l in open(f"{TR[st]}/{sid}.txt", encoding="utf-8").read().splitlines() if l.strip()]
    return LINES[(st, sid)]


def wide(sentence, lines, k, sid=None):
    """eval/wide_excerpt.py, retrieval restricted to the member meeting of the first citation when the transcript is a pack."""
    cited = W.cited_times(sentence, lines)
    span = [(m["t0"], m["t1"]) for m in MEM.get(sid, []) if cited and m["t0"] - 5 <= cited[0] <= m["t1"] + 5][:1]
    return W.wide(sentence, lines, k, span[0] if span else None)


def judge(ex, s):
    for _ in range(3):
        reply = chat([{"role": "user", "content": J.PROMPT.format(excerpt=ex, sentence=s)}])
        f = re.findall(r"\{[^{}]*\"verdict\"[^{}]*\}", re.sub(r"<think>.*?</think>", "", reply, flags=re.S))
        try:
            v = json.loads(f[-1])
            if v.get("verdict") in ("supported", "contradicted", "unsupported"):
                return v["verdict"], v.get("why", "")
        except (IndexError, json.JSONDecodeError):
            pass
    return "unparsed", ""


jobs = []
for spec in a.runs:
    p = spec.split(":"); run, st = p[0], p[1]
    fs = sorted(glob.glob(f"{a.contr}/{run}-{st}-" + (p[2] if len(p) > 2 else "s?") + ".json"))
    for f in fs:
        for r in json.load(open(f, encoding="utf-8"))["rows"]:
            if r["verdict"] in a.verdict.split(","):
                jobs += [(spec, os.path.basename(f), r["id"], r["sentence"], r["verdict"], m) for m in a.modes.split(",")]
key = lambda j: "|".join((j[1], j[2], j[3], j[5]))
done = {}
if os.path.exists(a.out):
    for l in open(a.out, encoding="utf-8"):
        d = json.loads(l); done[d["key"]] = d
todo = [] if a.report_only else [j for j in jobs if key(j) not in done]
print(f"jobs {len(jobs)} (done {len(jobs) - len(todo)})", flush=True)


def one(j):
    spec, rep, sid, s, old, mode = j; L = lines_of(spec.split(":")[1], sid)
    ex = wide(s, L, a.k, sid) if mode == "wide" else J.excerpt(s, L) or J.retrieve(s, L)
    v, why = judge(ex, s)
    return dict(key=key(j), spec=spec, id=sid, sentence=s, old=old, mode=mode, verdict=v, why=why, ex_chars=len(ex or ""))


with open(a.out, "a", encoding="utf-8") as f, ThreadPoolExecutor(a.par) as ex:
    for d in ex.map(one, todo):
        done[d["key"]] = d; f.write(json.dumps(d, ensure_ascii=False) + "\n"); f.flush()
T = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
for j in jobs:
    d = done.get(key(j))
    if d:
        T[j[0]][j[5]][d["verdict"]] += 1
for spec in a.runs:
    w, n = T[spec]["wide"], T[spec]["narrow"]; nw, nn = max(1, sum(w.values())), max(1, sum(n.values()))
    print(f"{spec}: {a.verdict} units {sum(w.values())} | wide excerpt -> supported {w['supported'] / nw:.0%} contradicted {w['contradicted'] / nw:.0%} "
          f"unsupported {w['unsupported'] / nw:.0%} | same excerpt again (noise) -> supported {n['supported'] / nn:.0%} contradicted {n['contradicted'] / nn:.0%} unsupported {n['unsupported'] / nn:.0%}")
