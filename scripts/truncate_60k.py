#!/usr/bin/env python3
"""2026-11-12 user: meetings over Bolt's 64K context are not excluded but truncated to 60k prompt tokens, and the
questionnaire is adjusted to the truncation (questions whose evidence timestamp is after the cut are dropped,
thirds recomputed over the kept span; trap questions kept).
Usage: truncate_60k.py TR_DIR QA_DIR OUT_TR_DIR OUT_QA_DIR OUT_SPLIT ID:REQ_TOKENS ... [--url http://127.0.0.1:8798]
REQ_TOKENS = prompt size reported by llama-server for the full transcript (gives the prompt overhead)."""
import json, os, re, sys, requests
args = [x for x in sys.argv[1:] if not x.startswith("--url")]; URL = next((x.split("=", 1)[1] for x in sys.argv if x.startswith("--url=")), "http://127.0.0.1:8798")
TR, QA, OTR, OQA, OSP = args[:5]; LIMIT = 60000
tok = lambda s: len(requests.post(URL + "/tokenize", json={"content": s}, timeout=600).json()["tokens"])
def sec(ts):
    p = [int(x) for x in ts.split(":")]; return p[-1] + 60 * p[-2] + (3600 * p[0] if len(p) == 3 else 0)
os.makedirs(OTR, exist_ok=True); os.makedirs(OQA, exist_ok=True); ids = []
for spec in args[5:]:
    sid, req = spec.split(":"); lines = open(f"{TR}/{sid}.txt").read().split("\n"); full = "\n".join(lines)
    over = int(req) - tok(full); budget = LIMIT - over - 50
    lo, hi = 1, len(lines)
    while lo < hi:   # largest prefix of whole lines within the budget
        mid = (lo + hi + 1) // 2
        if tok("\n".join(lines[:mid])) <= budget: lo = mid
        else: hi = mid - 1
    kept = lines[:lo]; open(f"{OTR}/{sid}.txt", "w").write("\n".join(kept) + "\n")
    stamps = [sec(m.group(1)) for l in kept for m in [re.match(r"\[([\d:]+)\]", l)] if m]; t0, cut = stamps[0], stamps[-1]
    last_full = [sec(m.group(1)) for l in lines for m in [re.match(r"\[([\d:]+)\]", l)] if m][-1]
    d = json.load(open(f"{QA}/{sid}.json")); n0 = len(d["questions"]); qs = []
    for q in d["questions"]:
        if q.get("trap") or not q.get("ts"): qs.append(q); continue
        t = sec(q["ts"])
        if t <= cut: qs.append({**q, "slice": min(d["slices"] - 1, max(0, int(d["slices"] * (t - t0) / max(1, cut - t0))))})
    d["questions"] = qs; d["truncated_at"] = kept[-1][:12]; json.dump(d, open(f"{OQA}/{sid}.json", "w"), ensure_ascii=False, indent=1); ids.append(sid)
    print(f"{sid}: overhead {over} lines {lo}/{len(lines)} prompt ~{tok(''.join(x+chr(10) for x in kept)) + over} tok | kept {(cut - t0) / 60:.0f} of {(last_full - t0) / 60:.0f} min | questions {len(qs)}/{n0}")
json.dump({"heldout": ids}, open(OSP, "w"))
