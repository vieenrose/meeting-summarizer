"""Paired comparison of two judge_prose --units reports on the same sessions.

Per session: recall = covered recoverable gold points / recoverable points (all points without --rec). Reports the
mean difference B - A with a 95 % percentile bootstrap CI over sessions (paired resampling, 10 000 draws) and, at the
point level, a sign test on points covered by exactly one of the two (McNemar-style), which is less noisy with few
sessions. A gain is claimed only when the session CI excludes 0 (declare exploratory comparisons as such).

usage: paired_bootstrap.py --a reports/judge_prose_X.json --b reports/judge_prose_Y.json [--rec runs/v2/ms-gold-rec-dev]
       [--at 1000 --convert-a DIR --convert-b DIR]  (recall at a character budget: points whose block ends within it)
"""
import argparse
import json
import math
import os
import random


def per_session(path, rec):
    out = {}
    for r in json.load(open(path, encoding="utf-8"))["rows"]:
        if not r.get("parsed", True):
            continue
        n = int(r["n_points"])
        R = set(range(1, n + 1))
        if rec:
            g = json.load(open(os.path.join(rec, r["id"] + ".json"), encoding="utf-8"))
            R = set(g["recoverable"])
        out[r["id"]] = (set(r["covered"]) & R, R)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="baseline report")
    ap.add_argument("--b", required=True, help="candidate report")
    ap.add_argument("--rec")
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    A, B = per_session(a.a, a.rec), per_session(a.b, a.rec)
    sids = sorted(set(A) & set(B))
    ra = [len(A[s][0]) / max(1, len(A[s][1])) for s in sids]
    rb = [len(B[s][0]) / max(1, len(B[s][1])) for s in sids]
    d = [y - x for x, y in zip(ra, rb)]
    rng = random.Random(0)
    boots = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(a.draws))
    lo, hi = boots[int(0.025 * a.draws)], boots[int(0.975 * a.draws)]
    only_b = sum(len(B[s][0] - A[s][0]) for s in sids)
    only_a = sum(len(A[s][0] - B[s][0]) for s in sids)
    n_pts = sum(len(A[s][1]) for s in sids)
    # two-sided exact binomial sign test
    k, n = min(only_a, only_b), only_a + only_b
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    verdict = "GAIN" if lo > 0 else "LOSS" if hi < 0 else "inconclusive"
    print(f"{a.label or os.path.basename(a.b)} vs {os.path.basename(a.a)}: n={len(sids)} sessions, {n_pts} points | "
          f"recall {sum(ra)/len(ra):.3f} -> {sum(rb)/len(rb):.3f} diff {sum(d)/len(d):+.3f} CI95 [{lo:+.3f}, {hi:+.3f}] "
          f"| points only B {only_b} only A {only_a} sign-test p={p:.3f} | {verdict}")


if __name__ == "__main__":
    main()
