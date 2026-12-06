"""boundary_study.py — how window boundaries between 1-pass parts affect the merged summary (2026-11-18 study).
For each multi-part meeting: part spans from data/v5/n32k/<set>/parts.json + part transcripts; summary sentences + verdicts
from reports/v5_contr_lu/<run>.json (timestamps [m:ss] / [h:mm:ss] cited in each sentence).
Reports, per relative position inside the part (5 bins) and per distance to the nearest internal boundary:
  citations per transcript minute, contradiction rate; plus topic titles repeated across adjacent parts.
usage: boundary_study.py SET RUN [RUN ...]"""
import json, re, sys, os, collections
TS = re.compile(r"\[(\d+):(\d\d)(?::(\d\d))?\]")
def sec(m): a, b, c = m.groups(); return int(a) * 3600 + int(b) * 60 + int(c) if c else int(a) * 60 + int(b)
def span(path):
    t = [sec(m) for m in TS.finditer(open(path, encoding="utf-8").read())]
    return (min(t), max(t)) if t else None
st = sys.argv[1]; P = f"data/v5/n32k/{st}"; parts = json.load(open(f"{P}/parts.json"))
meet = collections.defaultdict(dict)
for pid, v in parts.items():
    sp = span(f"{P}/transcripts/{pid}.txt")
    if sp: meet[v["sid"]][v["i"]] = sp
meet = {s: [d[i] for i in sorted(d)] for s, d in meet.items() if len(d) >= int(os.environ.get("MINP", 2)) and len(d) <= int(os.environ.get("MAXP", 99))}
print(f"{st}: {len(meet)} multi-part meetings")
NB = 5; DB = [(0, 2), (2, 5), (5, 10), (10, 20), (20, 1e9)]
cit_pos = [0] * NB; min_pos = [0.0] * NB; con_pos = [[0, 0] for _ in range(NB)]
cit_d = [0] * len(DB); min_d = [0.0] * len(DB); con_d = [[0, 0] for _ in DB]
# transcript minutes per bin (denominators)
for s, sps in meet.items():
    bnd = [sps[i][0] for i in range(1, len(sps))] or [10**9]
    for a, b in sps:
        L = max(1, b - a)
        for k in range(NB): min_pos[k] += L / NB / 60
        for t in range(a, b, 10):
            d = min(abs(t - x) for x in bnd) / 60
            for j, (lo, hi) in enumerate(DB):
                if lo <= d < hi: min_d[j] += 10 / 60
nr = 0
for run in sys.argv[2:]:
    nr += 1
    rows = json.load(open(f"reports/v5_contr_lu/{run}.json"))["rows"]
    for r in rows:
        sps = meet.get(r["id"]);
        if not sps: continue
        ts = [sec(m) for m in TS.finditer(r["sentence"])]
        if not ts: continue
        t = ts[0]; bnd = [sps[i][0] for i in range(1, len(sps))] or [10**9]
        part = max(i for i in range(len(sps)) if t >= sps[i][0] - 30) if t >= sps[0][0] - 30 else 0
        a, b = sps[part]; k = min(NB - 1, max(0, int((t - a) / max(1, b - a) * NB)))
        d = min(abs(t - x) for x in bnd) / 60; j = next(j for j, (lo, hi) in enumerate(DB) if lo <= d < hi)
        c = r["verdict"] == "contradicted"
        cit_pos[k] += 1; con_pos[k][0] += c; con_pos[k][1] += 1
        cit_d[j] += 1; con_d[j][0] += c; con_d[j][1] += 1
print(f"runs {nr}")
print("position in part :", " | ".join(f"{k/NB:.1f}-{(k+1)/NB:.1f}: {cit_pos[k]/nr/min_pos[k]:.2f} cit/min, contr {con_pos[k][0]/max(1,con_pos[k][1]):.1%} (n={con_pos[k][1]})" for k in range(NB)))
print("dist to boundary :", " | ".join(f"{lo}-{hi if hi<1e9 else '∞'} min: {cit_d[j]/nr/max(1e-9,min_d[j]):.2f} cit/min, contr {con_d[j][0]/max(1,con_d[j][1]):.1%} (n={con_d[j][1]}, {min_d[j]:.0f} min)" for j, (lo, hi) in enumerate(DB)))
