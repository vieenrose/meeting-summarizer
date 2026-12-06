#!/usr/bin/env python3
"""2026-11-13 long-context probe for Bolt: 10 combos of 3 msdev meetings (~52-57k tokens), each meeting once in position 1, 2, 3
(combo i = meetings i, i+1, i+2 mod 10). Timestamps shifted (10 s gap), speakers renumbered so two meetings never share a label.
Questionnaire = the meetings' own questions, ts shifted, slice = position (so the d3 'thirds' are per-position scores).
Writes data/v5cat/{transcripts,qa}/msdev3_{i}.json|txt and data/v5cat/split_msdev3.json."""
import json, os, re
SP = json.load(open("data/split_msdev.json"))["heldout"]; TR = "data/moneyshow/transcripts"; QA = "data/qa_s40_cal/msdev"; O = "data/v5cat"
sec = lambda s: sum(int(x) * 60 ** i for i, x in enumerate(reversed(s.split(":"))))
fmt = lambda t: f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"
L = re.compile(r"^\[(\d+(?::\d+)+)\] (S(\d+): )?(.*)$")
for d in ("transcripts", "qa"): os.makedirs(f"{O}/{d}", exist_ok=True)
ids = []
for i in range(10):
    trip = [SP[(i + j) % 10] for j in range(3)]; out, qs, off, spk0 = [], [], 0, 0
    for pos, sid in enumerate(trip):
        last, mx = 0, 0
        for l in open(f"{TR}/{sid}.txt", encoding="utf-8").read().splitlines():
            m = L.match(l)
            if not m: continue
            t = sec(m[1]) + off; last = max(last, t)
            if m[2]: n = int(m[3]); mx = max(mx, n); out.append(f"[{fmt(t)}] S{n + spk0}: {m[4]}")
            else: out.append(f"[{fmt(t)}] {m[4]}")
        for q in json.load(open(f"{QA}/{sid}.json", encoding="utf-8"))["questions"]:
            q = dict(q, ts=fmt(sec(q["ts"]) + off), slice=pos, src=sid); qs.append(q)
        off = last + 10; spk0 += mx
    cid = f"msdev3_{i}"; ids.append(cid)
    open(f"{O}/transcripts/{cid}.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
    json.dump({"id": cid, "slices": 3, "questions": qs, "members": trip}, open(f"{O}/qa/{cid}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
json.dump({"heldout": ids, "note": "3 msdev meetings concatenated, v5_concat.py"}, open(f"{O}/split_msdev3.json", "w"), indent=1)
print(len(ids), "combos")
