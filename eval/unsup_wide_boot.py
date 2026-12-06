#!/usr/bin/env python3
"""Criterion 5 of docs/v5-final-test.md at the wide excerpt: unsupported rate after eval/unsup_recheck.py, paired bootstrap over meetings.
Two readings of "unsupported at the wide excerpt": strict = still unsupported; invented = unsupported or contradicted (unsup_recheck's own split).
Usage: unsup_wide_boot.py RECHECK.jsonl ARM REF SET [SET ...]   (ARM/REF = report prefix; REF may be PREFIX:SUFFIX, e.g. q38-s5:e4bOPD)"""
import collections, glob, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
out, arm, ref, sets = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
sys.argv = sys.argv[:1]   # dp_boot runs its command line at import
import dp_boot as D  # noqa: E402

W = {}
for l in open(out, encoding="utf-8"):
    d = json.loads(l)
    if d["mode"] == "wide": W[d["key"]] = d["verdict"]


def table(spec, st):
    p = spec.split(":"); fs = sorted(glob.glob(f"{D.CONTR}/{p[0]}-{st}-" + (p[1] if len(p) > 1 else "s?") + ".json"))
    T = collections.defaultdict(lambda: [0, 0, 0, 0]); miss = 0   # judged, narrow unsupported, wide strict, wide invented
    for f in fs:
        for r in json.load(open(f, encoding="utf-8"))["rows"]:
            if r["verdict"] not in D.V3 or D.junk(r["sentence"]): continue
            b = T[st + "/" + r["id"]]; b[0] += 1
            if r["verdict"] == "unsupported":
                w = W.get("|".join((os.path.basename(f), r["id"], r["sentence"], "wide"))); miss += w is None
                b[1] += 1; b[2] += w in (None, "unsupported"); b[3] += w != "supported"
    return T, miss


A, R = {}, {}
for st in sets:
    a, ma = table(arm, st); r, mr = table(ref, st); A.update(a); R.update(r)
    if ma or mr: print(f"{st}: units without a wide verdict (kept unsupported): arm {ma} ref {mr}")
ids = sorted(set(A) & set(R)); print(f"meetings {len(ids)} (arm {len(A)} ref {len(R)})")


def rate(T, k):
    def f(I):
        G = collections.defaultdict(lambda: [0, 0])
        for i in I: G[i.split("/")[0]][0] += T[i][k]; G[i.split("/")[0]][1] += T[i][0]
        return {s: 100 * v[0] / max(1, v[1]) for s, v in G.items()}
    return f


for k, name in ((1, "narrow"), (2, "wide, still unsupported"), (3, "wide, unsupported or contradicted (invented)")):
    fa, fr = rate(A, k), rate(R, k); a, r = fa(ids), fr(ids)
    print(f"{name}\n  arm " + " / ".join(f"{a[s]:.2f}" for s in sets) + " | ref " + " / ".join(f"{r[s]:.2f}" for s in sets))
    for s in sets:
        I = [i for i in ids if i.startswith(s + "/")]; d = D.boot(lambda J: fa(J)[s] - fr(J)[s], I)
        print(f"  {s}: delta {d[0]:+.2f} pt [{d[1]:+.2f}, {d[2]:+.2f}]")
    d = D.boot(lambda J: sum(fa(J)[s] - fr(J)[s] for s in sets) / len(sets), ids)
    print(f"  set-avg delta {d[0]:+.2f} pt [{d[1]:+.2f}, {d[2]:+.2f}] P(<0) {d[3]:.3f}" + (f" | guard <= +1 pt: {'pass' if d[0] <= 1 else 'FAIL'}" if k > 1 else ""))
