"""Dense-list conversion targets from Claude Haiku (low effort), for the E2B / E4B students.

For every train session with teacher notes, the deployed calls are reproduced exactly (eval/conversion_prompts.py:
segment_list_prompt per 20-min segment compacted to 3900 chars, then overview_prompt over <= 25 points spread in
time). Haiku answers each call; for moneyshow the request also carries the episode's human key points as a guide
(the training row keeps the plain request, so the student learns to pick them). Lines are kept only if they open
with a [ts] of that segment's notes; at most list_cap; duplicates dropped.

Held-out sessions are refused (asserted): h38 (split_v2), q12, rt_dev, ali20, MS-dev, MS held-out.

Writes <out>/<sid>.json = {"segments": [{"prompt", "target", "m"}], "overview": {"prompt", "target"}, "points"}.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from eval.conversion_prompts import CITE, compact_notes, list_cap, overview_prompt, segment_list_prompt, segment_notes, trim_to_sentence  # noqa: E402

HELDOUT = ["data/split_v2.json", "data/split_rt_quick12.json", "data/split_rt_dev.json", "data/split_ali20.json",
           "data/split_msdev.json", "data/split_moneyshow.json"]
SYSTEM = "你是精確的會議摘要助手。嚴格照使用者的要求輸出，不加任何說明、前言或 Markdown。使用台灣繁體中文。"
GUIDE = ("\n\n參考（只給你看）：一位編輯為整集節目寫的重點如下。屬於這一段時間、而且筆記裡有提到的重點優先列出；"
         "筆記裡沒有的內容一律不要寫。\n")


def heldout():
    out = set()
    for f in HELDOUT:
        out |= set(json.load(open(f))["heldout"])
    return out


def haiku(cwd, prompt, retries=3, system=None):
    cmd = ["claude", "-p", "--model", "haiku", "--effort", "low", "--tools", "", "--mcp-config", "empty_mcp.json",
           "--strict-mcp-config", "--disable-slash-commands", "--setting-sources", "", "--no-session-persistence",
           "--system-prompt", system or SYSTEM, "--output-format", "json"]
    for _ in range(retries):
        try:
            r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, cwd=cwd, timeout=180)
            j = json.loads(r.stdout)
            if not j.get("is_error") and j.get("result"):
                return j["result"].strip(), j.get("total_cost_usd", 0)
        except (subprocess.TimeoutExpired, json.JSONDecodeError):
            pass
    return "", 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--journals", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--guide", default="data/moneyshow/targets")
    ap.add_argument("--segment-min", type=int, default=20)
    ap.add_argument("--max-journal-chars", type=int, default=3900)
    ap.add_argument("--overview", type=int, default=500, help="0 = no overview call (list-only deployment)")
    ap.add_argument("--list-cap", type=int, default=12)
    ap.add_argument("--list-frac", type=float, default=2 / 3)
    ap.add_argument("--cwd", required=True, help="empty dir holding empty_mcp.json")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    bad = heldout()
    os.makedirs(a.out, exist_ok=True)
    jobs = []
    for d in a.journals:
        for f in sorted(glob.glob(f"{d}/*.json")):
            sid = os.path.basename(f)[:-5]
            if sid in bad:
                continue
            assert sid not in bad
            rec = json.load(open(f, encoding="utf-8"))
            if rec.get("notes"):
                jobs.append((sid, rec["notes"], (rec.get("timing") or {}).get("meeting_s", 0)))
    if a.limit:
        jobs = jobs[:a.limit]
    from distill.ms_gold import key_points
    cost = []

    def one(job):
        sid, notes, meeting_s = job
        p = os.path.join(a.out, sid + ".json")
        if os.path.exists(p):
            return
        md = os.path.join(a.guide, sid + ".md")
        guide = GUIDE + "\n".join(key_points(open(md, encoding="utf-8").read())) if os.path.exists(md) else ""
        segs, points = [], []
        for sp, j, k, span in segment_notes(notes, meeting_s, a.segment_min):
            fp = compact_notes(sp, a.max_journal_chars)
            m = list_cap(fp, a.list_cap, a.list_frac)
            prompt = segment_list_prompt(fp, j, k, span, m)
            reply, c = haiku(a.cwd, prompt + guide)
            cost.append(c)
            known, seen, keep = {n["ts"] for n in fp}, set(), []
            for l in reply.splitlines():
                l = re.sub(r"^[-*•\d.、\s]+(?=\[)", "", l.strip())
                t = CITE.match(l)
                body = CITE.sub("", l).strip()
                if t and t.group(1) in known and body and body not in seen and len(body) <= 60:
                    seen.add(body)
                    keep.append(l)
            keep = keep[:m]
            if keep:
                segs.append({"prompt": prompt, "target": "\n".join(keep), "m": m, "part": j, "parts": k})
                points += keep
        if not points:
            return
        sub = points if len(points) <= 25 else [points[round(t * (len(points) - 1) / 24)] for t in range(25)]
        op, ov = "", ""
        if a.overview:
            op = overview_prompt(sub, a.overview)
            ov, c = haiku(a.cwd, op)
            cost.append(c)
            ov = trim_to_sentence(re.sub(r"\s+", "", ov)[:int(a.overview * 1.2)])   # deployed max_tokens ~ 1.3x
        json.dump({"segments": segs, "overview": {"prompt": op, "target": ov, "sub": sub}, "points": points, "notes": notes},
                  open(p, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"{sid}: {len(segs)} segments, {len(points)} points, overview {len(ov)} chars", flush=True)

    list(ThreadPoolExecutor(a.workers).map(one, jobs))
    print(f"done {len(jobs)} sessions, haiku cost ${sum(cost):.2f}")


if __name__ == "__main__":
    main()
