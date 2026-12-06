#!/usr/bin/env python3
"""2026-11-16 contradicted / unsupported rate by unit type of an RD summary (line-bounded units, reports/v5_contr_lu):
first sentence of a topic, other body sentences, 決定 items, 待辦 items.
usage: [CONTR=reports/v5_contr_lu] unit_types.py ARM SET [SET ...]      (ARM = tag-n32k; all seeds pooled; dev+ sets: dpivod dpali dpa4)
"""
import collections, glob, json, os, re, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, "eval"); import judge_prose_tx as J  # noqa: E402
CONTR = os.environ.get("CONTR", "reports/v5_contr_lu"); arm, sets = sys.argv[1], sys.argv[2:]
text = lambda o: o.get("prose") or o.get("display") or o.get("raw") or ""
tot = collections.defaultdict(collections.Counter)
for d in sets:
    c = collections.defaultdict(collections.Counter)
    for f in sorted(glob.glob(f"{CONTR}/{arm}-{d}-s*.json")):
        run = os.path.basename(f)[:-5]; typ = {}
        for p in glob.glob(f"runs/student/{run}/*.json"):
            mid = os.path.basename(p)[:-5]; prose = text(json.load(open(p))); sec = "body"; first = False
            for line in prose.splitlines():
                h = re.match(r"^#+\s*(.*?)\s*$", line)
                if h:
                    sec = "決定" if h.group(1) == "決定" else "待辦" if h.group(1) == "待辦" else "body"; first = sec == "body"; continue
                for s in J.sentences(line, True):
                    typ[(mid, s)] = sec if sec != "body" else ("1re phrase" if first else "autres"); first = False
        for r in json.load(open(f))["rows"]:
            t = typ.get((r["id"], r["sentence"]), "?"); c[t][r["verdict"]] += 1; tot[t][r["verdict"]] += 1
    print(d, " | ".join(f"{t} n={sum(v.values())} contr {v['contradicted'] / max(1, sum(v.values())):.1%} unsup {v['unsupported'] / max(1, sum(v.values())):.1%}" for t, v in sorted(c.items())))
if len(sets) > 1:
    print("all", " | ".join(f"{t} n={sum(v.values())} contr {v['contradicted'] / max(1, sum(v.values())):.1%} unsup {v['unsupported'] / max(1, sum(v.values())):.1%}" for t, v in sorted(tot.items())))
