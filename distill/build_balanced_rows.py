"""Rows for the balanced SFT pilot (2026-11-07). Keeps teacher sentences the local judge marks supported, removes near-duplicates across windows, rejects sessions left with an empty quarter. Usage: build_balanced_rows.py OUT.jsonl TAG:TRANSCRIPTS:TEACHER_DIR:VERDICT_JSON ..."""
import json, os, re, sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../eval")
src = open(os.path.dirname(os.path.abspath(__file__)) + "/../eval/onepass_summary.py", encoding="utf-8").read()
PROMPT = re.search(r'PROMPT_PROSE_BAL = """(.*?)"""', src, re.S).group(1)
TS = re.compile(r"^\[(\d+(?::\d+)+)\]", re.M); AN = re.compile(r"\[(\d+(?::\d+)+)\]")
sec = lambda t: sum(int(x) * 60 ** i for i, x in enumerate(reversed(t.split(":"))))
out = open(sys.argv[1], "w", encoding="utf-8"); st = Counter(); dropq = Counter(); totq = Counter()
for spec in sys.argv[2:]:
    tag, tr, teacher, verdict = spec.split(":")
    rows = defaultdict(list)
    for r in json.load(open(verdict))["rows"]:
        rows[r["id"]].append(r)
    for sid, rs in rows.items():
        tx = open(f"{tr}/{sid}.txt", encoding="utf-8").read()
        stamps = [sec(t) for t in TS.findall(tx)]; t0, t1 = min(stamps), max(stamps); span = max(1, t1 - t0 + 1)
        keep = []; seen = []; quarters = Counter()
        for r in rows[sid]:
            m = AN.search(r["sentence"]); q = min(3, (sec(m.group(1)) - t0) * 4 // span) if m else 0; totq[q] += 1
            body = AN.sub("", r["sentence"])
            if r["verdict"] != "supported" or not m:
                dropq[q] += 1; st["dropped_verdict"] += 1; continue
            if any(SequenceMatcher(None, body, b).ratio() > 0.8 for b in seen[-30:]):
                st["dropped_dup"] += 1; continue
            seen.append(body); keep.append(r["sentence"]); quarters[q] += 1
        if len(quarters) < 4:
            st[f"rejected_empty_quarter_{tag}"] += 1; continue
        out.write(json.dumps({"session": sid, "messages": [{"role": "user", "content": PROMPT.format(tx=tx)}, {"role": "assistant", "content": "\n".join(keep)}], "loss_turns": [1]}, ensure_ascii=False) + "\n")
        st[f"rows_{tag}"] += 1; st["kept"] += len(keep)
print(dict(st), "drop rate by quarter", {q: round(dropq[q] / max(1, totq[q]), 2) for q in range(4)})
