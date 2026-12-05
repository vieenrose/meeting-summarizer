"""Download audio-only copies of the selected IVOD sessions (evaluation use only).

IVOD serves each session as HLS: ~10 s MPEG-TS segments of 720p video with the AAC audio muxed
in, and no audio-only rendition. Reading the playlist sequentially is ~1.5x real time, so
segments are fetched over a few parallel connections, concatenated, and only the audio stream
is kept (no re-encode). Segments are deleted afterwards. Completed sessions are skipped.
"""
import argparse
import json
import os
import shutil
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

UA = {"User-Agent": "meeting-summarizer-eval/1.0 (research; low rate)"}


def get(url: str, timeout: int = 60) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as resp:
        return resp.read()


def segment_urls(playlist_url: str) -> list:
    base = playlist_url.rsplit("/", 1)[0] + "/"
    master = get(playlist_url).decode()
    chunklist = next(l for l in master.splitlines() if l and not l.startswith("#"))
    media = get(base + chunklist).decode()
    return [base + l for l in media.splitlines() if l and not l.startswith("#")]


def fetch_segment(url: str, path: str, retries: int = 5) -> None:
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return
    for attempt in range(retries):
        try:
            data = get(url, timeout=60)
            with open(path + ".tmp", "wb") as f:
                f.write(data)
            os.replace(path + ".tmp", path)
            return
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(3 * (attempt + 1))


def duration(path: str) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=nw=1:nk=1", path], capture_output=True, text=True)
    try:
        return float(out.stdout.strip())
    except ValueError:
        return 0.0


def fetch_session(session: dict, out_dir: str, connections: int) -> str:
    dest = os.path.join(out_dir, f"ivod_{session['ivod_id']}.m4a")
    want = session["duration_s"] * 0.98
    if os.path.exists(dest) and duration(dest) >= want:
        return f"skip {dest}"
    seg_dir = os.path.join(out_dir, f".seg_{session['ivod_id']}")
    os.makedirs(seg_dir, exist_ok=True)
    t0 = time.time()
    urls = segment_urls(session["video_url"])
    paths = [os.path.join(seg_dir, f"{i:05d}.ts") for i in range(len(urls))]
    with ThreadPoolExecutor(max_workers=connections) as pool:
        list(pool.map(fetch_segment, urls, paths))

    concat = os.path.join(seg_dir, "concat.txt")
    with open(concat, "w") as f:
        f.writelines(f"file '{os.path.abspath(p)}'\n" for p in paths)
    tmp = dest + ".part.m4a"
    result = subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", concat,
                             "-vn", "-c:a", "copy", "-bsf:a", "aac_adtstoasc", tmp],
                            capture_output=True, text=True)
    got = duration(tmp) if os.path.exists(tmp) else 0.0
    if result.returncode != 0 or got < want:
        return (f"FAILED {session['ivod_id']}: rc={result.returncode} got {got:.0f}s of "
                f"{session['duration_s']}s {result.stderr[-300:]}")
    os.replace(tmp, dest)
    shutil.rmtree(seg_dir)
    return f"ok {dest} {got / 60:.0f} min, {len(urls)} segments in {(time.time() - t0) / 60:.1f} min"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/ivod_eval_manifest.json")
    ap.add_argument("--out-dir", default="data/audio")
    ap.add_argument("--connections", type=int, default=8, help="parallel segment downloads (total)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    sessions = json.load(open(args.manifest, encoding="utf-8"))["sessions"]
    for i, s in enumerate(sessions, 1):
        try:
            msg = fetch_session(s, args.out_dir, args.connections)
        except Exception as e:  # keep going; a rerun resumes from the segments already on disk
            msg = f"FAILED {s['ivod_id']}: {type(e).__name__}: {e}"
        print(f"[{i}/{len(sessions)}] {msg}", flush=True)


if __name__ == "__main__":
    main()
