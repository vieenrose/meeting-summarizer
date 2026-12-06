"""2026-11-11 coverage lever without training: long meetings (> --min-min minutes) are summarised per time chunk (~--chunk-min each)
with the RD prompt, then merged by code (topics in time order, 決定/待辦 items unioned). Why: on q12 the one-pass student puts 55 % of
its anchors in the first quarter (E4B 30 %) and covers .75/.70/.45 of the gold points by third.
  rd_chunked.py prep SPLIT TRANSCRIPTS WORK        -> WORK/tx/SID@k.txt, WORK/split.json (short sessions are listed in WORK/short.json)
  rd_chunked.py merge SPLIT WORK CHUNK_OUT SHORT_SRC OUT   (short sessions are copied from SHORT_SRC, a normal one-pass run)
  rd_chunked.py condense SPLIT TRANSCRIPTS WORK CHUNK_OUT WORK2   (2026-11-11 extract-then-write: the transcript lines cited by the
      chunk summaries, +-CH_CTX lines, become a condensed transcript WORK2/tx/SID.txt for a normal one-pass run; WORK2/split.json)"""
import json, os, re, shutil, sys
sec = lambda t: sum(int(x) * 60 ** i for i, x in enumerate(reversed(t.split(":"))))
MINMIN = float(os.environ.get("CH_MIN_MIN", 75)); CHMIN = float(os.environ.get("CH_CHUNK_MIN", 50))
cmd = sys.argv[1]; ids = json.load(open(sys.argv[2]))["heldout"]
if cmd == "prep":
    tr, work = sys.argv[3], sys.argv[4]; os.makedirs(work + "/tx", exist_ok=True); ch = []; short = []
    for sid in ids:
        lines = open(f"{tr}/{sid}.txt", encoding="utf-8").read().splitlines(); cur = None; tl = []
        for l in lines:
            m = re.match(r"\[(\d+(?::\d+)+)\]", l); cur = sec(m.group(1)) if m else cur; tl.append(cur)
        ts = [t for t in tl if t is not None]; t0, t1 = min(ts), max(ts); dur = (t1 - t0) / 60
        if dur <= MINMIN:
            short.append(sid); continue
        n = max(2, round(dur / CHMIN))
        for k in range(n):
            part = [l for l, t in zip(lines, tl) if min(n - 1, ((t if t is not None else t0) - t0) * n // max(1, t1 - t0)) == k]
            open(f"{work}/tx/{sid}@{k}.txt", "w", encoding="utf-8").write("\n".join(part) + "\n"); ch.append(f"{sid}@{k}")
    json.dump({"heldout": ch}, open(work + "/split.json", "w")); json.dump(short, open(work + "/short.json", "w")); print("chunks", len(ch), "short", len(short))
elif cmd == "condense":
    tr, work, cout, w2 = sys.argv[3:7]; os.makedirs(w2 + "/tx", exist_ok=True); short = set(json.load(open(work + "/short.json"))); CTX = int(os.environ.get("CH_CTX", 1)); done = []
    for sid in ids:
        if sid in short: continue
        lines = open(f"{tr}/{sid}.txt", encoding="utf-8").read().splitlines(); an = set(); k = 0
        while os.path.exists(f"{cout}/{sid}@{k}.json"):
            an |= set(re.findall(r"\[(\d+(?::\d+)+)\]", json.load(open(f"{cout}/{sid}@{k}.json", encoding="utf-8"))["prose"])); k += 1
        if k == 0 or os.path.exists(f"{work}/tx/{sid}@{k}.txt"): print("incomplete", sid); continue
        keep = set()
        for i, l in enumerate(lines):
            m = re.match(r"\[(\d+(?::\d+)+)\]", l)
            if m and m.group(1) in an: keep |= set(range(max(0, i - CTX), min(len(lines), i + CTX + 1)))
        open(f"{w2}/tx/{sid}.txt", "w", encoding="utf-8").write("\n".join(lines[i] for i in sorted(keep)) + "\n"); done.append(sid)
        print(sid, "lines", len(lines), "kept", len(keep), "chars", sum(len(lines[i]) for i in keep))
    json.dump({"heldout": done}, open(w2 + "/split.json", "w"))
else:
    work, cout, ssrc, out = sys.argv[3:7]; os.makedirs(out, exist_ok=True); short = set(json.load(open(work + "/short.json"))); miss = 0
    for sid in ids:
        if sid in short:
            if os.path.exists(f"{ssrc}/{sid}.json"): shutil.copy(f"{ssrc}/{sid}.json", f"{out}/{sid}.json")
            else: miss += 1
            continue
        topics = []; items = {"決定": [], "待辦": []}; k = 0; ok = True
        while os.path.exists(f"{work}/tx/{sid}@{k}.txt"):
            f = f"{cout}/{sid}@{k}.json"
            if not os.path.exists(f): ok = False; break
            for blk in re.split(r"^## ", json.load(open(f, encoding="utf-8"))["prose"], flags=re.M)[1:]:
                title = blk.splitlines()[0].strip()
                if title in items: items[title] += [l.strip() for l in blk.splitlines()[1:] if l.strip().startswith("-") and not re.fullmatch(r"-\s*無[。.]?", l.strip())]
                else: topics.append("## " + blk.strip())
            k += 1
        if not ok: miss += 1; continue
        prose = "\n\n".join(topics) + "".join(f"\n\n## {h}\n\n" + ("\n".join(v) if v else "- 無") for h, v in items.items())
        json.dump({"prose": prose, "chunks": k}, open(f"{out}/{sid}.json", "w", encoding="utf-8"), ensure_ascii=False)
    print("merged", len(os.listdir(out)), "missing", miss)
