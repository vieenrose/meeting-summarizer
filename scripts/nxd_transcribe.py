"""Transcribe with Prime Minutes' STT stack (nemo-x-asr-diarizer.cpp: X-ASR + Nemotron-3) into "[m:ss] Sn: text" (2026-11-05).
Its --windows output tags one block per 2.93 s of audio. A line closes on a speaker change or past --max-s. Script conversion only
(protected s2twp), never a correction of what the ASR said. Run with /media/big-disk-2/xasr/venv.
Usage: nxd_transcribe.py AUDIO_16k.wav OUT.txt [--threads 8] [--max-s 20]"""
import argparse, json, os, re, subprocess, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s2twp_protected import protected_s2twp  # noqa: E402

X = "/media/big-disk-2/xasr"; HOP = 70400 / 24000
BLOCK = re.compile(r"^\[(\d+)/\d+\]$"); TAG = re.compile(r"^ ?Speaker (\d+):(.*)$")


def ts(t):
    t = int(t); h, m, s = t // 3600, t % 3600 // 60, t % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def to_lines(raw, max_s):
    """raw = --windows text; returns [(start_s, speaker, text)]"""
    out, cur, k = [], None, 0
    for l in raw.splitlines():
        b = BLOCK.match(l.strip())
        if b:
            k = int(b.group(1)); continue
        m = TAG.match(l)
        if not m:
            continue
        t0 = (k - 1) * HOP; who = int(m.group(1)); txt = m.group(2)
        if cur is None or cur[1] != who or t0 - cur[0] >= max_s:
            cur = [t0, who, ""]; out.append(cur)
        cur[2] += txt
    return [(a, b, re.sub(r"\s+", " ", c).strip()) for a, b, c in out if c.strip()]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("wav"); ap.add_argument("out"); ap.add_argument("--threads", type=int, default=8); ap.add_argument("--max-s", type=float, default=20)
    a = ap.parse_args()
    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(a.out))) as d:
        r = subprocess.run([f"{X}/nxd/build/nemo-x-asr-diarizer", "--models-bundle", f"{X}/nxd_models/nemotron3-diar-plus-x-asr.gguf", "--audio", a.wav, "--threads", str(a.threads),
                            "--windows", "--out", f"{d}/w.txt", "--json"], capture_output=True, text=True, check=True)
        raw = open(f"{d}/w.txt", encoding="utf-8").read()
    tele = json.loads(r.stdout); conv = protected_s2twp(); lines = to_lines(raw, a.max_s)
    open(a.out, "w", encoding="utf-8").write("".join(f"[{ts(t)}] S{w + 1}: {conv(x)}\n" for t, w, x in lines))
    print(f"{a.out}: {tele['audio_s'] / 60:.1f} min, {len(lines)} lines, {tele['speakers']} speakers, rtf {tele['rtf']:.3f}", flush=True)
