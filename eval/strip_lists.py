#!/usr/bin/env python3
"""2026-11-16 step 0 of round 5: "no lists" variant of the compact format, WITHOUT generation.
The `## 決定` / `## 待辦` lists are generated after the topic sections, so cutting them is exactly what a grammar without lists would
give for the topics. Writes DST_RUN (prose cut before `## 決定`) and, when the line-bounded report of SRC exists, the report of DST
with the rows of the remaining units (the q38 verdict of a unit does not depend on the rest of the summary).
usage: strip_lists.py SRC_ARM DST_ARM SET [SET ...] [--seeds 1 2 3 4]     e.g. strip_lists.py ps3nc-n32k ps3ncNL-n32k msdev q12 ali20
"""
import glob, json, os, re, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, "eval"); import judge_prose_tx as J  # noqa: E402
a = sys.argv[1:]; seeds = ["1", "2", "3", "4"]
if "--seeds" in a: i = a.index("--seeds"); seeds = a[i + 1:]; a = a[:i]
src, dst, sets = a[0], a[1], a[2:]; D = "reports/v5_contr_lu"
cut = lambda p: re.split(r"(?m)^#+\s*(?:決定|待辦)\s*$", p)[0].rstrip() + "\n"
for d in sets:
    for s in seeds:
        S, T = f"runs/student/{src}-{d}-s{s}", f"runs/student/{dst}-{d}-s{s}"
        if not os.path.isdir(S): continue
        os.makedirs(T, exist_ok=True); keep = {}; n0 = n1 = 0
        for f in glob.glob(f"{S}/*.json"):
            o = json.load(open(f)); p = o.get("prose") or ""; q = cut(p); n0 += len(p); n1 += len(q)
            json.dump({"prose": q, "src": S}, open(f"{T}/{os.path.basename(f)}", "w"), ensure_ascii=False)
            keep[os.path.basename(f)[:-5]] = set(J.sentences(q, True))
        msg = f"{dst}-{d}-s{s}: meetings {len(keep)} chars {n0} -> {n1}"
        R = f"{D}/{src}-{d}-s{s}.json"
        if os.path.exists(R):
            r = json.load(open(R)); rows = [x for x in r["rows"] if x["sentence"] in keep.get(x["id"], ())]
            json.dump({**{k: v for k, v in r.items() if k != "rows"}, "candidate": T, "rows": rows, "note": f"rows of {R} outside the lists"},
                      open(f"{D}/{dst}-{d}-s{s}.json", "w"), ensure_ascii=False)
            msg += f" | units {len(r['rows'])} -> {len(rows)}"
        print(msg)
