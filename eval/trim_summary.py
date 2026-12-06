"""Deterministic clean-up of a one-pass summary run: drop a sentence cut by the token cap, optionally the filler subject and a character cap. Usage: trim_summary.py IN OUT [--strip] [--cap N]"""
import argparse, glob, json, os, re
ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("dst"); ap.add_argument("--strip", action="store_true"); ap.add_argument("--cap", type=int, default=0)
a = ap.parse_args(); os.makedirs(a.dst, exist_ok=True)
END = re.compile(r"\[\d+:\d+(?::\d+)?\]\s*[。！？]?")   # a kept sentence ends at its complete anchor
for f in glob.glob(a.src + "/*.json"):
    d = json.load(open(f, encoding="utf-8")); p = d["prose"]
    last = None
    for last in END.finditer(p): pass
    if last: p = p[:last.end()].rstrip()
    if a.strip: p = p.replace("會中提到", "")
    if a.cap and len(p) > a.cap:
        ends = [m.end() for m in END.finditer(p) if m.end() <= a.cap]
        if ends: p = p[:ends[-1]].rstrip()
    d["prose"] = p; json.dump(d, open(os.path.join(a.dst, os.path.basename(f)), "w", encoding="utf-8"), ensure_ascii=False)
