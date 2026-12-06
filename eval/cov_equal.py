#!/usr/bin/env python3
"""2026-11-16 "coverage at equal length" (docs/review-2026-11-16.md §7.2): d3 coverage of an arm against mobile-v2 cut to its length
(eval/len_equal.py -> {EQ}-{set}-{u,r1,r2}). Coverage of a meeting = correct non-trap answers / questions, summed over the runs
(same rule as eval/arm_boot.py); Δ = mean over meetings, bootstrap of meetings inside each set, set-avg = equal weight per set.
usage: cov_equal.py ARM EQ SET [SET ...]      e.g. cov_equal.py g0mc-n32k mv2eqG0 msdev q12 ali20
"""
import glob, json, random, statistics as st, sys
arm, eq, sets = sys.argv[1], sys.argv[2], sys.argv[3:]; rnd = random.Random(7)
def load(pat):
    T = {}
    for f in sorted(glob.glob(f"reports/dev_d3/{pat}.json")):
        for r in json.load(open(f))["rows"]:
            t = T.setdefault(r["id"], [0, 0, 0, 0]); t[0] += sum(1 for v, tr in zip(r["v"], r["trap"]) if v == 1 and not tr); t[1] += r["n"]; t[2] += r.get("chars", 0); t[3] += 1
    return T
D = {}
for d in sets:
    A, B = load(f"{arm}-{d}-s?"), load(f"{eq}-{d}-*"); ids = sorted(set(A) & set(B))
    if not ids: print(d, "missing", len(A), len(B)); continue
    D[d] = [(A[i][0] / max(1, A[i][1]), B[i][0] / max(1, B[i][1]), A[i][2] / A[i][3], B[i][2] / B[i][3]) for i in ids]
def boot(f, n=4000):
    x = sorted(f() for _ in range(n)); return x[int(.025 * n)], x[int(.975 * n)]
res = lambda rows: st.mean(a - b for a, b, *_ in rows)
for d, rows in D.items():
    lo, hi = boot(lambda: res([rnd.choice(rows) for _ in rows]))
    print(f"{d}: n={len(rows)} cov {st.mean(r[0] for r in rows):.3f} vs {st.mean(r[1] for r in rows):.3f} Δ {res(rows):+.3f} [{lo:+.3f},{hi:+.3f}] | chars {st.mean(r[2] for r in rows):.0f} vs {st.mean(r[3] for r in rows):.0f}")
if len(D) > 1:
    lo, hi = boot(lambda: st.mean(res([rnd.choice(rows) for _ in rows]) for rows in D.values()))
    print(f"set-avg Δ {st.mean(res(r) for r in D.values()):+.3f} [{lo:+.3f},{hi:+.3f}]")
