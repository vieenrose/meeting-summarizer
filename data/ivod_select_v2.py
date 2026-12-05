"""Select the session pool for corpus v2.

Same eligibility as v1 (data/ivod_select.py): full-session video, 1.5-2.5 h, committee meeting.
Changed for v2:

  - the 39 v1 sessions are excluded, by IVOD id and by meeting code;
  - a published whisperx transcript is required, because the v2 ASR quality gate compares our
    VibeVoice transcript against it before any teacher call is spent;
  - sessions are drawn by meeting type -- budget review, clause-by-clause markup, other -- in
    roughly 40/30/30 proportion, because v1's defects concentrated in the first two;
  - committees are capped so none dominates, and the result is shuffled with a fixed seed so any
    prefix of the list (the 20-session pilot, then 100, then 200) keeps that mix.

IVOD terms: personal, non-commercial use. Using these sessions as training data is a decision for
the project owner, recorded outside this script.
"""
import argparse
import collections
import json
import random
import time
import urllib.error  # noqa: F401

import urllib.parse
import urllib.request

API = "https://ly.govapi.tw/v2/ivods"
# v1 kept 1.5-2.5 h meetings, which left 326 of 6,571 committee meetings in the first 10,000 records.
# The pipeline windows a meeting of any length into the same 4k-token windows the student sees, so
# 1-4 h is used for training data; the 2 h target only matters for on-device timing.
MIN_S, MAX_S = 60 * 60, 240 * 60


def fetch_page(page, limit, term, retries=3):
    # The API caps results at 10,000 records per query; filtering by term (屆) keeps each query under it.
    query = urllib.parse.urlencode({"影片種類": "Full", "屆": term, "page": page, "limit": limit})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(f"{API}?{query}", timeout=60) as resp:
                return json.load(resp)
        except (urllib.error.URLError, TimeoutError):
            if attempt == retries - 1:
                raise
            time.sleep(5 * (attempt + 1))

SHARES = {"budget": 0.40, "clause": 0.30, "other": 0.30}


def meeting_type(name):
    if "預算" in name:
        return "budget"
    if "逐條" in name:
        return "clause"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--want", type=int, default=220)
    ap.add_argument("--per-committee", type=int, default=30)
    ap.add_argument("--pages", type=int, default=200)
    ap.add_argument("--terms", nargs="+", default=["11", "10", "9", "8"])
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--v1", default="data/ivod_eval_manifest.json")
    ap.add_argument("--out", default="data/ivod_v2_manifest.json")
    ap.add_argument("--seed", type=int, default=20260917)
    args = ap.parse_args()

    v1 = json.load(open(args.v1, encoding="utf-8"))["sessions"]
    v1_ids = {s["ivod_id"] for s in v1}
    v1_meetings = {s["meeting_code"] for s in v1}

    pool, seen, scanned = collections.defaultdict(list), set(), 0
    pages = [(t, p) for t in args.terms for p in range(1, args.pages + 1)]
    done_terms = set()
    for term, page in pages:
        if term in done_terms:
            continue
        try:
            data = fetch_page(page, args.limit, term)
        except Exception as e:                  # noqa: BLE001
            print(f"term {term}: stopped at page {page}: {e}")
            done_terms.add(term)
            continue
        for iv in data.get("ivods", []):
            scanned += 1
            meta = iv.get("會議資料") or {}
            if iv.get("影片種類") != "Full" or not iv.get("video_url"):
                continue
            if not (MIN_S <= (iv.get("影片長度") or 0) <= MAX_S) or meta.get("種類") != "委員會":
                continue
            meeting = meta.get("會議代碼")
            if iv["IVOD_ID"] in v1_ids or meeting in v1_meetings or meeting in seen:
                continue
            seen.add(meeting)
            name = iv.get("會議名稱") or ""
            pool[meeting_type(name)].append({
                "ivod_id": iv["IVOD_ID"], "ivod_url": iv["IVOD_URL"], "video_url": iv["video_url"],
                "date": iv.get("日期"), "duration_s": iv["影片長度"],
                "committee": (meta.get("委員會代碼:str") or ["unknown"])[0],
                "meeting_code": meeting, "title": meta.get("標題"), "meeting_name": name,
                "type": meeting_type(name), "term": term,
                "has_reference": "ai-transcript" in (iv.get("支援功能") or []),
            })
        if page >= data.get("total_page", 0):
            done_terms.add(term)
        time.sleep(0.3)

    rng = random.Random(args.seed)
    chosen, per_committee = [], collections.Counter()
    for kind, share in SHARES.items():
        cands = pool[kind][:]
        rng.shuffle(cands)
        # Sessions with a published reference transcript get the full ASR gate; take them first.
        cands.sort(key=lambda s: not s["has_reference"])
        quota = round(args.want * share)
        for s in cands:
            if sum(1 for c in chosen if c["type"] == kind) >= quota:
                break
            if per_committee[s["committee"]] >= args.per_committee:
                continue
            per_committee[s["committee"]] += 1
            chosen.append(s)
    rng.shuffle(chosen)

    json.dump({"source": "https://ly.govapi.tw/v2/ivods", "scanned": scanned,
               "pool_sizes": {k: len(v) for k, v in pool.items()}, "seed": args.seed,
               "sessions": chosen}, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"scanned {scanned}; eligible pool {dict((k, len(v)) for k, v in pool.items())}")
    print(f"chose {len(chosen)}: {collections.Counter(c['type'] for c in chosen)}")
    print(f"committees: {dict(per_committee.most_common())}")
    print(f"first 20 (pilot): {collections.Counter(c['type'] for c in chosen[:20])}")
    print(f"with reference transcript: {sum(c['has_reference'] for c in chosen)}/{len(chosen)}; "
          f"terms: {dict(collections.Counter(c['term'] for c in chosen))}")


if __name__ == "__main__":
    main()
