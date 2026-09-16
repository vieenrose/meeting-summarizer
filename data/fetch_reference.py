"""Fetch the Legislative Yuan's own whisperx transcript for each session, as a second opinion.

Our transcripts come from VibeVoice-ASR-Streaming-1.5B and they are noisy on purpose: the
student has to summarise what the phone actually hears, so the noise stays. This reference is
NOT a replacement for them and must never be merged into data/transcripts.

It exists to settle questions the noisy text alone cannot. When our transcript says 15萬列車
or 110億元, a second independent ASR of the same audio tells us whether that is what was said
or an artefact. The rule that follows from the noise staying: a gold summary must remain
derivable from OUR transcript. The reference decides which reading of a garbled line is right;
it never licenses a fact that appears only in the reference, because a student reading the
noisy input could never produce it.

Source: https://ly.govapi.tw/v2/ivod/<id>, field transcript.whisperx (whisperx segments with
start/end seconds), alongside pyannote speaker turns.
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

API = "https://ly.govapi.tw/v2/ivod/%s"


def fmt_ts(seconds):
    s = int(seconds)
    h, m, s = s // 3600, (s % 3600) // 60, s % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def fetch(ivod_id, retries=3):
    req = urllib.request.Request(API % ivod_id,
                                 headers={"User-Agent": "meeting-summarizer/1.0",
                                          "Accept": "application/json"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.load(resp)["data"]
        except (urllib.error.URLError, TimeoutError, KeyError) as exc:
            if attempt == retries - 1:
                raise
            time.sleep(5 * (attempt + 1))
            del exc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/ivod_eval_manifest.json")
    ap.add_argument("--out", default="data/reference")
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()

    manifest = json.load(open(args.manifest, encoding="utf-8"))
    rows = manifest if isinstance(manifest, list) else manifest.get("sessions", [])
    os.makedirs(args.out, exist_ok=True)

    for row in rows:
        sid = "ivod_%s" % row["ivod_id"]
        if args.only and sid not in args.only:
            continue
        path = os.path.join(args.out, sid + ".txt")
        if os.path.exists(path):
            print(f"{sid}: already have it")
            continue
        try:
            data = fetch(row["ivod_id"])
        except Exception as exc:                                    # noqa: BLE001
            print(f"{sid}: FAILED {exc}")
            continue
        segs = (data.get("transcript") or {}).get("whisperx") or []
        if not segs:
            print(f"{sid}: no whisperx transcript published")
            continue
        with open(path, "w", encoding="utf-8") as fh:
            for seg in segs:
                text = (seg.get("text") or "").strip()
                if text:
                    fh.write(f"[{fmt_ts(seg.get('start', 0))}] {text}\n")
        print(f"{sid}: {len(segs)} segments -> {path}")


if __name__ == "__main__":
    sys.exit(main())
