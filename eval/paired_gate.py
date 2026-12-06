"""Pooled paired gate for two reading arms A (baseline) and B (candidate) across domains.

--pairs A_report:B_report ...  judge_prose_tx reports of the same split for both arms (one pair per domain).
Per session: contradicted sentences / session and contradiction share, from the local judge; then, with --haiku N,
the same metrics re-judged by Claude Haiku (low effort, calibrated prompt; eval/judge_calibration.py) on N random
sentences per session per arm, arm-blind (units shuffled together). Paired bootstrap over the pooled sessions
(10k resamples), CI95; per-domain means printed.
"""
import argparse
import collections
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eval.judge_calibration import SYSTEM, TX  # noqa: E402

V = ("supported", "contradicted", "unsupported")


def boot(diffs, n=10000, seed=0):
    rng = random.Random(seed)
    m = [sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n)]
    m.sort()
    return sum(diffs) / len(diffs), m[int(0.025 * n)], m[int(0.975 * n)]


def per_session(rows):
    s = collections.defaultdict(collections.Counter)
    for r in rows:
        if r.get("verdict") in V:
            s[r["id"]][r["verdict"]] += 1
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--haiku", type=int, default=0, help="sentences per session per arm re-judged by Haiku")
    ap.add_argument("--cwd", default=os.path.expanduser("~/.cache/ms-tools/haiku_cwd"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", help="jsonl of the Haiku units")
    a = ap.parse_args()
    sess, units = [], []
    rng = random.Random(0)
    for pr in a.pairs:
        fa, fb = pr.split(":")
        ra, rb = json.load(open(fa, encoding="utf-8"))["rows"], json.load(open(fb, encoding="utf-8"))["rows"]
        sa, sb = per_session(ra), per_session(rb)
        dom = os.path.basename(fb)
        for sid in sorted(set(sa) & set(sb)):
            sess.append((dom, sid, sa[sid], sb[sid]))
        if a.haiku:
            for arm, rows in (("A", ra), ("B", rb)):
                by = collections.defaultdict(list)
                for r in rows:
                    if r.get("verdict") in V:
                        by[r["id"]].append(r)
                for sid, rs in by.items():
                    for r in rng.sample(rs, min(a.haiku, len(rs))):
                        units.append({"dom": dom, "arm": arm, "sid": sid, "sentence": r["sentence"], "gemma": r["verdict"]})
    print(f"{len(sess)} paired sessions")
    for name, f in (("contradicted/session", lambda c: c["contradicted"]),
                    ("contradiction share", lambda c: c["contradicted"] / max(1, sum(c.values())))):
        d = [f(b) - f(x) for _, _, x, b in sess]
        m, lo, hi = boot(d)
        print(f"gemma {name}: B-A {m:+.3f} CI95 [{lo:+.3f}, {hi:+.3f}]")
        for dom in sorted({s[0] for s in sess}):
            sub = [(f(x), f(b)) for dd, _, x, b in sess if dd == dom]
            print(f"   {dom}: A {sum(p[0] for p in sub) / len(sub):.3f} B {sum(p[1] for p in sub) / len(sub):.3f} (n={len(sub)})")
    if not units:
        return
    from distill.haiku_list_targets import haiku
    from eval.judge_prose_tx import PROMPT, excerpt
    from summarizer.ingest import parse_line
    rng.shuffle(units)
    cache = {}

    def one(u):
        sid = u["sid"]
        if sid not in cache:
            cache[sid] = [parse_line(l) for l in open(os.path.join(TX[sid.split("_")[0]], sid + ".txt"), encoding="utf-8") if l.strip()]
        ex = excerpt(u["sentence"], cache[sid])
        if not ex:
            u["haiku"] = "uncited"
            return u
        reply, _ = haiku(a.cwd, PROMPT.format(excerpt=ex, sentence=u["sentence"]), system=SYSTEM)
        found = re.findall(r"\{[^{}]*\"verdict\"[^{}]*\}", reply)
        try:
            u["haiku"] = json.loads(found[-1]).get("verdict", "unparsed")
        except (IndexError, json.JSONDecodeError):
            u["haiku"] = "unparsed"
        return u
    units = list(ThreadPoolExecutor(a.workers).map(one, units))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fo:
            for u in units:
                fo.write(json.dumps(u, ensure_ascii=False) + "\n")
    rate = collections.defaultdict(lambda: [0, 0])
    for u in units:
        if u["haiku"] in V:
            rate[(u["dom"], u["sid"], u["arm"])][0] += u["haiku"] == "contradicted"
            rate[(u["dom"], u["sid"], u["arm"])][1] += 1
    keys = sorted({(d, s) for d, s, _ in rate if (d, s, "A") in rate and (d, s, "B") in rate})
    d = [rate[k + ("B",)][0] / rate[k + ("B",)][1] - rate[k + ("A",)][0] / rate[k + ("A",)][1] for k in keys]
    m, lo, hi = boot(d)
    print(f"haiku contradiction share ({len(units)} units, {len(keys)} sessions): B-A {m:+.3f} CI95 [{lo:+.3f}, {hi:+.3f}]")
    for arm in "AB":
        c = sum(rate[k + (arm,)][0] for k in keys)
        t = sum(rate[k + (arm,)][1] for k in keys)
        print(f"   arm {arm}: {c}/{t} = {c / max(1, t):.3f}")


if __name__ == "__main__":
    main()
