"""Pick the best checkpoint from a scored report, by held-out results rather than training reward.

A candidate must not be worse than the starting point on the things GRPO could quietly trade
away: more hard-zero summaries, or notes that recall less of the teacher's facts. Among those
that pass, highest mean reward wins, then most sessions passing validation.
"""
import re
import sys

report, run_dir = sys.argv[1], sys.argv[2]
rows = []
for line in open(report, encoding="utf-8"):
    m = re.search(r"(\S+)\s+pass (\d+)/\d+\s+reward ([\d.]+)\s+zeros (\d+)\s+notes-recall (\d+)%", line)
    if m:
        rows.append({"label": m.group(1), "pass": int(m.group(2)), "reward": float(m.group(3)),
                     "zeros": int(m.group(4)), "recall": int(m.group(5))})
start = next((r for r in rows if not r["label"].startswith(("checkpoint-", "final"))), None)
cands = [r for r in rows if r["label"].startswith(("checkpoint-", "final"))]
if start:
    cands = [r for r in cands if r["zeros"] <= start["zeros"] and r["recall"] >= start["recall"] - 3]
if not cands:
    print("", end="")
    sys.exit(0)
best = max(cands, key=lambda r: (r["reward"], r["pass"]))
print(f"{run_dir}/{best['label']}")
