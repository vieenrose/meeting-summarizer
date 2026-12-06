"""2026-11-11 position-bias diagnostics (consultation item 1). rd_diag_prep.py SPLIT TRANSCRIPTS BALANCED_RUN WORK
  WORK/l3/SID.txt   last third of the meeting only (original timestamps)  -> can the model summarise the end when it is all it sees?
  WORK/plan/SID.txt forced plan line: up to 6 evenly spaced topics (title + time range) of BALANCED_RUN (chunked arm, anchors spread)."""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sec = lambda t: sum(int(x) * 60 ** i for i, x in enumerate(reversed(t.split(":"))))
sp, tr, bal, w = sys.argv[1:5]; os.makedirs(w + "/l3", exist_ok=True); os.makedirs(w + "/plan", exist_ok=True)
for sid in json.load(open(sp))["heldout"]:
    lines = open(f"{tr}/{sid}.txt", encoding="utf-8").read().splitlines(); cur = None; tl = []
    for l in lines:
        m = re.match(r"\[(\d+(?::\d+)+)\]", l); cur = sec(m.group(1)) if m else cur; tl.append(cur)
    ts = [t for t in tl if t is not None]; t0, t1 = min(ts), max(ts); cut = t0 + (t1 - t0) * 2 / 3
    open(f"{w}/l3/{sid}.txt", "w", encoding="utf-8").write("\n".join(l for l, t in zip(lines, tl) if t is not None and t >= cut) + "\n")
    f = f"{bal}/{sid}.json"
    if not os.path.exists(f): continue
    items = []
    for blk in re.split(r"^## ", json.load(open(f, encoding="utf-8"))["prose"], flags=re.M)[1:]:
        title = re.sub(r"[；（）\[\]#\n]", "", blk.splitlines()[0]).strip()[:30]; an = sorted(re.findall(r"\[(\d+(?::\d+)+)\]", blk), key=sec)
        if title not in ("決定", "待辦") and an and len(title) >= 2: items.append((sec(an[0]), f"{title}（{an[0]}–{an[-1]}）"))
    items.sort(); n = min(6, len(items))
    if n >= 3: open(f"{w}/plan/{sid}.txt", "w", encoding="utf-8").write("# 計畫：" + "；".join(items[i * len(items) // n][1] for i in range(n)))
print("l3", len(os.listdir(w + "/l3")), "plans", len(os.listdir(w + "/plan")))
