"""Select Legislative Yuan IVOD sessions for the zh-TW evaluation set.

Source: g0v LY API (https://ly.govapi.tw/v2/ivods), which mirrors IVOD metadata and HLS URLs.
IVOD terms allow personal, non-commercial use only: this set is for private evaluation and is
never redistributed or used as training data without a separate decision.

Criteria: full-session videos ("Full"), 1.5-2.5 h, committee meetings, spread across committees
and dates so no single committee dominates.
"""
import argparse
import collections
import json
import time
import urllib.parse
import urllib.request

API = "https://ly.govapi.tw/v2/ivods"
MIN_S, MAX_S = 90 * 60, 150 * 60


def fetch_page(page: int, limit: int, retries: int = 3) -> dict:
    # The API rejects limit=200 (HTTP 413); 100 works. Only top-level filters are honoured,
    # so committee type is filtered client-side.
    query = urllib.parse.urlencode({"影片種類": "Full", "page": page, "limit": limit})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(f"{API}?{query}", timeout=60) as resp:
                return json.load(resp)
        except (urllib.error.URLError, TimeoutError):
            if attempt == retries - 1:
                raise
            time.sleep(5 * (attempt + 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--want", type=int, default=40)
    ap.add_argument("--per-committee", type=int, default=4)
    ap.add_argument("--pages", type=int, default=130)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--out", default="data/ivod_eval_manifest.json")
    args = ap.parse_args()

    chosen, per_committee, seen_meetings = [], collections.Counter(), set()
    scanned = 0
    for page in range(1, args.pages + 1):
        data = fetch_page(page, args.limit)
        for iv in data.get("ivods", []):
            scanned += 1
            meta = iv.get("會議資料") or {}
            if iv.get("影片種類") != "Full" or not iv.get("video_url"):
                continue
            if not (MIN_S <= (iv.get("影片長度") or 0) <= MAX_S):
                continue
            if meta.get("種類") != "委員會":
                continue
            committees = meta.get("委員會代碼:str") or ["unknown"]
            committee = committees[0]
            meeting = meta.get("會議代碼")
            if meeting in seen_meetings or per_committee[committee] >= args.per_committee:
                continue
            seen_meetings.add(meeting)
            per_committee[committee] += 1
            chosen.append({
                "ivod_id": iv["IVOD_ID"],
                "ivod_url": iv["IVOD_URL"],
                "video_url": iv["video_url"],
                "date": iv.get("日期"),
                "duration_s": iv["影片長度"],
                "committee": committee,
                "meeting_code": meeting,
                "title": meta.get("標題"),
                "meeting_name": iv.get("會議名稱"),
            })
            if len(chosen) >= args.want:
                break
        if len(chosen) >= args.want or page >= data.get("total_page", 0):
            break
        time.sleep(0.5)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"source": API, "terms": "IVOD: personal, non-commercial use; evaluation only",
                   "criteria": {"type": "Full", "min_s": MIN_S, "max_s": MAX_S, "kind": "委員會"},
                   "scanned": scanned, "sessions": chosen}, f, ensure_ascii=False, indent=1)
    print(f"scanned {scanned}, chose {len(chosen)} across {len(per_committee)} committees -> {args.out}")
    for c, n in per_committee.most_common():
        print(f"  {n}  {c}")


if __name__ == "__main__":
    main()
