"""2026-11-10 Coverage at equal length: cut a long summary to the RD budget (onepass_summary.rd_len rule).
head = first sentences up to the budget; spread = sentences sorted by anchor, evenly subsampled to the budget.
Usage: budget_truncate.py SRC_DIR TRANSCRIPTS OUT_PREFIX [--like DIR]  (--like: budget = length of the same session in DIR)"""
import json, os, re, sys, glob
src, tr, out = sys.argv[1:4]; like = sys.argv[5] if len(sys.argv) > 5 else None
CTS = re.compile(r"^\[(\d+(?::\d+)+)\]", re.M); CAN = re.compile(r"\[(\d+(?::\d+)+)\]")
csec = lambda t: sum(int(x) * 60 ** i for i, x in enumerate(reversed(t.split(":"))))
for f in sorted(glob.glob(f"{src}/*.json")):
    sid = os.path.basename(f)[:-5]; d = json.load(open(f, encoding="utf-8"))
    ts = [csec(t) for t in CTS.findall(open(f"{tr}/{sid}.txt", encoding="utf-8").read())]
    B = min(2200, 400 + round(6 * (max(ts) - min(ts)) / 3600) * 100)
    if like and os.path.exists(f"{like}/{sid}.json"):
        B = len(json.load(open(f"{like}/{sid}.json", encoding="utf-8"))["prose"])
    S = [s for s in re.split(r"(?<=[。！？])", d["prose"].replace("\n", "")) if s.strip()]
    head = []; n = 0
    for s in S:
        if n + len(s) > B and head: break
        head.append(s); n += len(s)
    T = sorted(S, key=lambda s: csec(CAN.search(s).group(1)) if CAN.search(s) else 0)
    k = max(1, round(B / (sum(map(len, S)) / len(S)))); k = min(k, len(T))
    spread = [T[int((i + 0.5) * len(T) / k)] for i in range(k)]
    for name, sel in (("head", head), ("spread", spread)):
        os.makedirs(f"{out}{name}", exist_ok=True)
        json.dump({"prose": "".join(sel)}, open(f"{out}{name}/{sid}.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(sid, "budget", B, "full", len(d["prose"]), "head", n, "spread", sum(map(len, spread)))
