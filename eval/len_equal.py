#!/usr/bin/env python3
"""2026-11-16 P0b: "coverage at equal length" control. Cut a list-format summary (mobile-v2: one item per paragraph) down to the
per-meeting length of another arm by dropping items, then score it with d3 like any run.
usage: len_equal.py SRC_RUN OUT_PREFIX TARGET_RUN [TARGET_RUN ...]   -> OUT_PREFIX-u (evenly spaced items), -r1, -r2 (random items, same rule)
Length = content characters as counted by eval/qa_score_d3.py (anchors, whitespace, # and - removed).
Target length of a meeting = mean over the TARGET runs (seeds). Meetings missing from the targets are copied unchanged.
"""
import json, os, random, re, statistics, sys

src, outp, targets = sys.argv[1], sys.argv[2], sys.argv[3:]
text = lambda o: o.get("prose") or o.get("display") or o.get("raw") or ""
clen = lambda s: len(re.sub(r"\[\d+(?::\d+)+\]|\s|#|-", "", s))
join = lambda head, items: "\n\n".join(head + items)


def pick(head, items, target, order):   # largest k whose text fits the target; order(k) -> sorted indices
    for k in range(len(items), 0, -1):
        s = join(head, [items[i] for i in order(k)])
        if clen(s) <= target: return s, k
    return join(head, [items[order(1)[0]]]), 1


stats = []
for v in ("u", "r1", "r2"): os.makedirs(f"{outp}-{v}", exist_ok=True)
for f in sorted(os.listdir(src)):
    if not f.endswith(".json"): continue
    paras = [p for p in text(json.load(open(os.path.join(src, f)))).split("\n\n") if p.strip()]
    head = paras[:1] if paras and not paras[0].lstrip().startswith("[") and len(paras[0].strip()) < 12 else []; items = paras[len(head):]
    tl = [clen(text(json.load(open(os.path.join(t, f))))) for t in targets if os.path.exists(os.path.join(t, f))]
    full = join(head, items); target = statistics.mean(tl) if tl else clen(full); n = len(items)
    even = lambda k: sorted({round(i * (n - 1) / max(1, k - 1)) for i in range(k)}) if k > 1 else [n // 2]
    for v in ("u", "r1", "r2"):
        rs = random.Random(f"{f}{v}"); order = even if v == "u" else (lambda k, rs=rs: sorted(rs.sample(range(n), k)))
        s, k = (full, n) if clen(full) <= target or not items else pick(head, items, target, order)
        json.dump({"prose": s}, open(f"{outp}-{v}/{f}", "w"), ensure_ascii=False)
        if v == "u": stats.append((clen(full), target, clen(s), n, k))
print(f"{outp}: n={len(stats)} median content chars src {statistics.median(x[0] for x in stats):.0f} target {statistics.median(x[1] for x in stats):.0f} "
      f"out {statistics.median(x[2] for x in stats):.0f} | items {statistics.median(x[3] for x in stats):.0f} -> {statistics.median(x[4] for x in stats):.0f} "
      f"| meetings already shorter {sum(x[0] <= x[1] for x in stats)}")
