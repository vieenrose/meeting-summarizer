"""AISHELL-4 (OpenSLR-111, CC BY-SA 4.0) TextGrids -> "[m:ss] Sn: text" transcripts, zh-TW via s2twp (no audio, no ASR correction).
Same contract as scripts/alimeeting_prepare.py. Usage: aishell4_prepare.py /media/big-disk-2/aishell4 data/aishell4/transcripts"""
import glob, os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from scripts.alimeeting_prepare import convert_session
from summarizer.ingest import opencc_s2twp
src, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
conv = opencc_s2twp()
seen = {}
for p in sorted(glob.glob(os.path.join(src, "*", "TextGrid", "*.TextGrid"))):
    sid = "aishell4_" + os.path.basename(p)[:-9]
    try:
        lines, dur = convert_session(p, lambda t: conv(re.sub(r"<sil>|<[^>]*>", "", t)).strip())
    except ValueError as e:
        print("skip malformed", sid, e); continue
    lines = [l for l in lines if re.search(r": \S", l)]
    if len(lines) < 100: continue
    open(os.path.join(out, sid + ".txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    seen[sid] = (len(lines), int(dur))
print(len(seen), "sessions; minutes median", sorted(d // 60 for _, d in seen.values())[len(seen) // 2])
