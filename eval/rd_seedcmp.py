"""2026-11-10 Paired multi-seed read of two RD arms (q38 verdicts reports/spark/q38_{ARM}s{k}-{set}.json, coverage reports/coverage/...).
Per set: mean contradiction %, coverage, exact, coverage of the last third of the gold points; paired per-session bootstrap (sessions
resampled, seeds averaged within session) 90 % CI of B - A. Usage: rd_seedcmp.py A_PREFIX B_PREFIX --seeds 2 3 4 5"""
import argparse, json, random, statistics as st
from collections import defaultdict
ap = argparse.ArgumentParser(); ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--seeds", nargs="+", default=["2", "3", "4", "5"])
a = ap.parse_args()


def load(pfx, s):
    con = defaultdict(list); cov = defaultdict(list); ex = defaultdict(list); last = defaultdict(list)
    for k in a.seeds:
        by = defaultdict(list)
        for r in json.load(open(f"reports/spark/q38_{pfx}s{k}-{s}.json"))["rows"]:
            by[r["id"]].append(r["verdict"] == "contradicted")
        for sid, v in by.items(): con[sid].append(100 * sum(v) / len(v))
        for r in json.load(open(f"reports/coverage/{pfx}s{k}-{s}.json"))["rows"]:
            n = r["n_points"]; cov[r["id"]].append(r["coverage"]); ex[r["id"]].append(len(r.get("exact", [])) / max(1, n))
            lt = [p for p in range(1, n + 1) if (p - 1) * 3 // n == 2]; last[r["id"]].append(sum(p in r["covered"] for p in lt) / max(1, len(lt)))
    return [{sid: st.mean(v) for sid, v in d.items()} for d in (con, cov, ex, last)]


rng = random.Random(0)
for s in ("msdev", "q12", "ali20"):
    A, B = load(a.a, s), load(a.b, s); out = [s]
    for name, x, y in zip(("contr%", "cov", "exact", "last3rd"), A, B):
        ids = sorted(set(x) & set(y)); d = [y[i] - x[i] for i in ids]
        bs = sorted(st.mean(rng.choices(d, k=len(d))) for _ in range(4000))
        out.append(f"{name} {st.mean(x[i] for i in ids):.2f}->{st.mean(y[i] for i in ids):.2f} d={st.mean(d):+.2f} [{bs[200]:+.2f},{bs[3800]:+.2f}]")
    print(f"n={len(ids)} " + " | ".join(out))
