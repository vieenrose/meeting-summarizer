"""Compression-pass study table: original (s5-*) vs compressed (c0-*) per domain x arm. Length from the prose files,
coverage from judge_prose_glmgo, sentence verdicts from judge_prose_tx_glmgo (per-session rates, so long lists don't dominate)."""
import glob, json, os, statistics as st
from compress_pass import items

DOMS, ARMS = ("msdev", "q12", "ali20"), os.environ.get("ARMS", "e2bOPD e4bOPD e2bC1 e2bC2").split()
JUDGE = os.environ.get("JUDGE", "haiku")   # glmgo for the first c0/c1 study


def lengths(d):
    fs = glob.glob(f"runs/student/{d}/*.json")
    it = [items(json.load(open(f))["prose"]) for f in fs]
    return st.median(sum(map(len, i)) for i in it), st.median(map(len, it))


def tx(t):
    p = f"reports/judge_prose_tx_{JUDGE}_{t}.json"
    if not os.path.exists(p):
        return None
    rows = [r for r in json.load(open(p))["rows"] if r["verdict"] in ("supported", "contradicted", "unsupported")]
    n = len(rows); s = len({r["id"] for r in rows})
    c = sum(r["verdict"] == "contradicted" for r in rows); u = sum(r["verdict"] == "unsupported" for r in rows)
    return c / n, u / n, c / s


def cov(t):
    p = f"reports/judge_prose_{JUDGE}_{t}.json"
    return json.load(open(p))["coverage"] if os.path.exists(p) else None


def ret(t):
    p = f"reports/retention_{JUDGE}_{t}.json"
    if not os.path.exists(p):
        return None
    d = json.load(open(p)); return d["retention"], d["lost"], d["distorted"]


def bad_anchors(t, o):   # % of output items whose [m:ss] is not an anchor of the original list
    ts = lambda l: l[1:l.index("]")]
    b = n = 0
    for fn in glob.glob(f"runs/student/{t}/*.json"):
        src = {ts(l) for l in items(json.load(open(f"runs/student/{o}/" + os.path.basename(fn)))["prose"])}
        got = [ts(l) for l in items(json.load(open(fn))["prose"])]
        b += sum(x not in src for x in got); n += len(got)
    return b / max(1, n)


f = lambda x, s="{:.2f}": "–" if x is None else s.format(x)
print("| dom | arm | pass | chars (med) | items (med) | coverage | contr. % | unsup. % | contr./session | retention | lost % | distorted % | bad anchor % |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for d in DOMS:
    for a in ARMS:
        for tag, t in (("orig", f"s5-{d}-{a}"), ("c0", f"c0-{d}-{a}"), ("c1", f"c1-{d}-{a}"), ("c2", f"c2-{d}-{a}")):
            if not glob.glob(f"runs/student/{t}/*.json"):
                continue
            ch, n = lengths(t); x = tx(t); r = ret(t) if tag != "orig" else None
            print(f"| {d} | {a} | {tag} | {ch:.0f} | {n:.0f} | {f(cov(t))} | {f(x and x[0]*100, '{:.0f}')} | "
                  f"{f(x and x[1]*100, '{:.0f}')} | {f(x and x[2])} | "
                  f"{f(r and r[0])} | {f(r and r[1]*100, '{:.0f}')} | {f(r and r[2]*100, '{:.0f}')} | {f(None if tag == 'orig' else bad_anchors(t, f's5-{d}-e2bOPD' if tag == 'c2' else f's5-{d}-{a}')*100, '{:.1f}')} |")
