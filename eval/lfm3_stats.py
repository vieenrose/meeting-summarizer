"""Token / restart stats per arm and domain from realtime_agent output dirs (notes, calls, restarts, prefill, decode)."""
import glob, json, os, sys
arms = {"lfm3-zs": "runs/lfm3_screen/read/{p}-lfm3", "e2bOPD": "runs/student/{p}-e2bOPD", "e4bOPD": "runs/student/{p}-e4bOPD",
        "lfm3-sft1": "runs/lfm3/read/{p}-sft1", "lfm3-opd1": "runs/lfm3/read/{p}-opd1"}
print(f"{'arm':10} {'dom':6} {'n':>3} {'notes':>6} {'calls':>6} {'restarts':>8} {'rst/call':>8} {'prefill':>8} {'decode':>7} {'dec/note':>8}")
for a, pat in arms.items():
    for p in ("msdev", "q12", "ali20"):
        fs = glob.glob(pat.format(p=p) + "/*.json")
        if not fs:
            continue
        rs = [json.load(open(f)) for f in fs]
        n = len(rs); m = lambda k: sum(r[k] for r in rs) / n
        notes = sum(len(r["notes"]) for r in rs) / n
        print(f"{a:10} {p:6} {n:3d} {notes:6.1f} {m('calls'):6.1f} {m('restarts'):8.1f} {m('restarts') / m('calls'):8.2f} "
              f"{m('prefill_tokens'):8.0f} {m('decode_tokens'):7.0f} {m('decode_tokens') / notes:8.1f}")
