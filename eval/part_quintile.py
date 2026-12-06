#!/usr/bin/env python3
"""2026-11-16 front-loading measure. Where in each part do the anchors of the summary fall (quintiles of the part's time span)?
part_quintile.py TAG N DOM[,DOM…] [SEEDS=1234]     reads runs/v5parts/{TAG}-n{N}k-{DOM}-s{seed}/*.json + data/v5/n{N}k/{DOM}/transcripts
Also prints the same over the whole meeting (anchors of all parts, quintiles of the meeting span): the number that matters to the reader."""
import collections, glob, json, os, re, statistics, sys

sec = lambda t: sum(int(x) * 60 ** i for i, x in enumerate(reversed(t.split(":"))))
tag, N, doms = sys.argv[1], sys.argv[2], sys.argv[3].split(","); seeds = sys.argv[4] if len(sys.argv) > 4 else "1234"
for d in doms:
    P = json.load(open(f"data/v5/n{N}k/{d}/parts.json")); Q = [0] * 5; MQ = [0] * 5; nt, ns, last = [], [], []
    span = collections.defaultdict(lambda: [10 ** 9, 0])
    for pid, p in P.items():
        ts = [sec(m) for m in re.findall(r"^\[(\d+(?::\d+)+)\]", open(f"data/v5/n{N}k/{d}/transcripts/{pid}.txt", encoding="utf-8").read(), re.M)]
        p["t"] = (min(ts), max(ts)); s = span[p["sid"]]; s[0] = min(s[0], min(ts)); s[1] = max(s[1], max(ts))
    per = collections.defaultdict(lambda: [0, 0])
    for s in seeds:
        for f in sorted(glob.glob(f"runs/v5parts/{tag}-n{N}k-{d}-s{s}/*.json")):
            pid = os.path.basename(f)[:-5]; t0, t1 = P[pid]["t"]; m0, m1 = span[P[pid]["sid"]]
            body = re.split(r"^## (?:決定|待辦)", json.load(open(f)).get("prose", ""), flags=re.M)[0]
            an = [sec(a) for a in re.findall(r"\[(\d+(?::\d+)+)\]", body)]
            if not an: continue
            for a in an:
                Q[min(4, max(0, (a - t0) * 5 // max(1, t1 - t0)))] += 1; MQ[min(4, max(0, (a - m0) * 5 // max(1, m1 - m0)))] += 1
            nt.append(len(re.findall(r"^## ", body, re.M))); ns.append(len(an)); last.append((max(an) - t0) / max(1, t1 - t0))
            per[(s, P[pid]["sid"])][0] += nt[-1]; per[(s, P[pid]["sid"])][1] += ns[-1]
    if not ns: print(f"{tag} n{N}k {d}: no run"); continue
    pc = lambda q: " / ".join(f"{100 * x / max(1, sum(q)):.0f}" for x in q)
    print(f"{tag:11s} n{N}k {d:8s} parts {len(ns):4d} | anchors by part quintile % {pc(Q)} | by meeting quintile % {pc(MQ)} | min meeting quintile {100 * min(MQ) / sum(MQ):.0f}% "
          f"| last anchor at {100 * statistics.mean(last):.0f}% of the part | per meeting: topics {statistics.mean(v[0] for v in per.values()):.1f} sentences {statistics.mean(v[1] for v in per.values()):.1f}")
