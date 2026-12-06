#!/usr/bin/env python3
"""2026-11-16 round 5 selection statistic (docs/v5-round5-plan.md §6), written before any round-5 output exists.
Per meeting m (seeds common to both arms summed): rate_m = contradicted / judged sentences (junk lines out, as eval/arm_boot.py
JUNK=author). Statistic = mean over meetings of (rate_arm_m - rate_ref_m), in points: every meeting weighs the same, whatever
its set or its number of sentences. Bootstrap: meetings resampled inside each set, 4000 draws -> 95 % CI and P(delta < 0).
Same for unsupported; length = content chars of the judged sentences per meeting and seed (relative difference of the means).
Per domain (ms = msdev, ivod = q12 + dpivod, ali = ali20 + dpali, a4 = dpa4) in second, non-inferiority flag at +3 points.
usage: [SETS=msdev,q12,ali20,dpivod,dpali,dpa4] [CONTR=reports/v5_contr_lu] [REF=g0mc-n32k] [VS=other-arm] [ALLREF=1] eval/dp_boot.py ARM [ARM ...]
       VS: also prints delta(ARM - VS) for every ARM (the shuffled-label control of the adoption rule).
       ALLREF=1: the reference uses ALL its seeds whatever the seeds of the arm (interim reading at 2 seeds: seeds 1-2 of g0mc-n32k
       are 0.4 pt under its 4-seed mean, A/A (1,2) vs (3,4) = -0.84 [-1.90, +0.15]; seeds are not paired across models anyway).
Round-5 criterion (§1): delta <= -1.0 pt, P(delta<0) >= 0.95, unsupported <= +1 pt, length within +-10 %; coverage: arm_boot.py on dev.
Since the 2nd plan review (2026-11-16) the criterion is "MET" only when ALL the guards below pass too:
  standardised delta  on the reference, a unit with a number is contradicted 23.0 % of the time against 11.6 %, and the rate grows
                 with the unit length (8 % under 15 chars, 27 % at 45-60): 10 % fewer chars per unit and 10 % fewer units with a
                 number lower the rate by ~0.9 pt for free. Standardised delta = sum over strata (length bin x has a number) of
                 w_ref(stratum) x (rate_arm - rate_ref), every meeting weighing the same (unit weight = 1 / units of its meeting);
                 with the composition of the reference it equals the raw delta. Required: <= -1.0 pt and P(<0) >= 0.95.
Added after the plan review (2026-11-16), printed as guards of the adoption rule (§6):
  c/1000 chars   contradicted per 1000 content chars, per meeting (the primary quantity of the bar, docs/review-2026-11-16.md §7.2)
  domain-weighted  mean over the 4 domains of the per-domain mean difference: dev+ is 57 ivod + 65 ali of 148 meetings, the frozen
                 test is 24/25/46/25 -> a gain carried by one domain must not decide; flag when it is not < 0
  specificity    share of units with a number, chars per unit, units per meeting: a model that learns to be vague lowers its
                 contradiction rate for free; fails when one of them drops by more than TOL = 3 % (relative) with P(<0) >= 0.95
  non-inferiority  per domain at +3 points: upper bound of the 95 % CI when the domain has >= 20 meetings (ivod, ali), point
                 estimate under 20 meetings (ms 10, a4 16: a bound of +3 is not reachable at that size even for A/A)
"""
import collections, glob, json, os, random, re, sys
REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CONTR = os.path.join("/home/luigi/meeting-summarizer", os.environ.get("CONTR", "reports/v5_contr_lu"))   # line-bounded units, titles not judged (the unit of every evaluation since 2026-11-16)
SETS = os.environ.get("SETS", "msdev,q12,ali20,dpivod,dpali,dpa4").split(","); REF = os.environ.get("REF", "g0mcNL-n32k")   # 2026-11-16 user: format without lists; arms are stripped first (eval/strip_lists.py ARM ARMNL sets)
ALLREF = os.environ.get("ALLREF") == "1"; TOL = float(os.environ.get("TOL", "3")); EDGES = (15, 25, 35, 45, 60)
DOMAIN = {"msdev": "ms", "q12": "ivod", "dpivod": "ivod", "ali20": "ali", "dpali": "ali", "dpa4": "a4"}
ANCH = re.compile(r"[\[［]\d+(?::\d+)+[\]］]"); V3 = ("supported", "contradicted", "unsupported")
NUM = re.compile(r"\d|[一二三四五六七八九十百千萬億兩]{2,}|[一二三四五六七八九十兩半][成倍趴%％]")


def junk(s):   # = arm_boot.junk_author
    t = re.sub(r"\[\d+:\d+(?::\d+)?\]", "", s); t = re.sub(r"[\s_\*#\-\\。.,，、:：()（）<>/️‍]+", "", t); t = re.sub(r"(決定|待辦|无|無|重點|摘要|時間錨點|錨點)", "", t)
    return len(t) < 4 or bool(re.search(r"錨點|摘要句數|修正：|重新檢查|依要求|【註|</h\d>", s))


def seeds(arm, d):
    return {int(re.search(r"-s(\d+)\.json$", f).group(1)): f for f in glob.glob(f"{CONTR}/{arm}-{d}-s*.json")}


def table(arm, d, use):
    """{set/meeting: [contradicted, unsupported, judged, chars, seeds, units with a number, {stratum: [contradicted, judged]}]} over the seeds in `use`.
    stratum = (length bin of the unit without its anchor, has a number)."""
    T = collections.defaultdict(lambda: [0, 0, 0, 0, len(use), 0, collections.defaultdict(lambda: [0, 0])]); fs = seeds(arm, d)
    for s in use:
        for r in json.load(open(fs[s]))["rows"]:
            if r["verdict"] in V3 and not junk(r["sentence"]):
                b = T[d + "/" + r["id"]]; b[0] += r["verdict"] == "contradicted"; b[1] += r["verdict"] == "unsupported"; b[2] += 1
                t = ANCH.sub("", r["sentence"]); b[3] += len(t); b[5] += bool(NUM.search(t))
                k = b[6][(sum(len(t) >= e for e in EDGES), bool(NUM.search(t)))]; k[0] += r["verdict"] == "contradicted"; k[1] += 1
    return T


def boot(stat, ids, n=4000, seed=1):
    rng = random.Random(seed); G = collections.defaultdict(list)
    for i in ids: G[i.split("/")[0]].append(i)
    d = sorted(stat([rng.choice(g) for g in G.values() for _ in g]) for _ in range(n))
    return stat(ids), d[int(.025 * n)], d[int(.975 * n)], sum(x < 0 for x in d) / n


def compare(arm, ref):
    A, R, note = {}, {}, []
    for d in SETS:
        use = sorted(set(seeds(arm, d)) & set(seeds(ref, d)))
        if not use:
            note.append(f"{d}: no common seed"); continue
        user = sorted(seeds(ref, d)) if ALLREF else use
        a, r = table(arm, d, use), table(ref, d, user); A.update(a); R.update(r)
        note.append(f"{d}: seeds {','.join(map(str, use))}" + (f" (ref {','.join(map(str, user))})" if user != use else ""))
    ids = sorted(i for i in set(A) & set(R) if A[i][2] and R[i][2]); lost = len(set(A) | set(R)) - len(ids)
    if not ids:
        print(f"{arm} vs {ref}: nothing to compare ({'; '.join(note)})"); return
    rt = lambda T, k: (lambda s: 100 * sum(T[i][k] / T[i][2] for i in s) / len(s))
    dl = lambda k: (lambda s: rt(A, k)(s) - rt(R, k)(s))
    ln = lambda T: (lambda s: sum(T[i][3] / T[i][4] for i in s) / len(s))
    rel = lambda s: 100 * (ln(A)(s) / ln(R)(s) - 1)
    f = lambda x, u="": f"{x[0]:+.2f}{u} [{x[1]:+.2f}, {x[2]:+.2f}] P(<0)={x[3]:.3f}"
    c, u, l = boot(dl(0), ids), boot(dl(1), ids), boot(rel, ids)
    k1 = lambda T: (lambda s: sum(1000 * T[i][0] / max(1, T[i][3]) for i in s) / len(s))
    dom = lambda i: DOMAIN.get(i.split("/")[0], i.split("/")[0])
    def dw(s):   # mean over domains of the per-domain mean difference (rate, points)
        G = collections.defaultdict(list)
        for i in s: G[dom(i)].append(100 * (A[i][0] / A[i][2] - R[i][0] / R[i][2]))
        return sum(sum(v) / len(v) for v in G.values()) / len(G)
    def std(s):   # standardised delta: strata of the reference as weights, every meeting weighing the same
        na, da, nr, dr = (collections.defaultdict(float) for _ in range(4))
        for i in s:
            for T, num, den in ((A, na, da), (R, nr, dr)):
                for k, (c, n) in T[i][6].items(): num[k] += c / T[i][2]; den[k] += n / T[i][2]
        ks = [k for k in dr if da.get(k)]
        return 100 * sum(dr[k] * (na[k] / da[k] - nr[k] / dr[k]) for k in ks) / max(1e-9, sum(dr[k] for k in ks))
    ck, cd, cs = boot(lambda s: k1(A)(s) - k1(R)(s), ids), boot(dw, ids), boot(std, ids)
    tot = lambda T, k, s: sum(T[i][k] for i in s)
    sp = [("units with a number %", lambda T, s: 100 * tot(T, 5, s) / tot(T, 2, s)), ("chars per unit", lambda T, s: tot(T, 3, s) / tot(T, 2, s)),
          ("units per meeting", lambda T, s: sum(T[i][2] / T[i][4] for i in s) / len(s))]
    # A/A (seeds 3,4 against 1,2 of the reference) moves these by up to 3 %: the guard needs the drop to be beyond TOL AND significant
    spec = [(n, g(A, ids), g(R, ids), boot(lambda s, g=g: 100 * (g(A, s) / g(R, s) - 1), ids, n=2000)) for n, g in sp]
    bad = lambda b: b[0] < -TOL and b[3] >= 0.95
    fail = []
    if not (c[0] <= -1.0 and c[3] >= 0.95): fail.append("delta")
    if not (cs[0] <= -1.0 and cs[3] >= 0.95): fail.append("standardised delta")
    if u[0] > 1.0: fail.append("unsupported")
    if abs(l[0]) > 10: fail.append("length")
    if ck[0] >= 0: fail.append("c/1000 chars")
    if cd[0] >= 0: fail.append("domain-weighted")
    fail += [f"specificity ({n})" for n, x, y, b in spec if bad(b)]
    print(f"{arm} vs {ref}: {len(ids)} meetings ({lost} without judged sentences in one arm) | {'; '.join(note)}")
    print(f"  rate per meeting: arm {rt(A, 0)(ids):.2f} % ref {rt(R, 0)(ids):.2f} % | delta {f(c, ' pt')}")
    print(f"  unsupported: arm {rt(A, 1)(ids):.2f} % ref {rt(R, 1)(ids):.2f} % | delta {f(u, ' pt')}")
    print(f"  content chars per meeting: arm {ln(A)(ids):.0f} ref {ln(R)(ids):.0f} | relative {f(l, ' %')}")
    print(f"  standardised delta (length x number strata, reference weights): {f(cs, ' pt')}")
    print(f"  c/1000 chars per meeting: arm {k1(A)(ids):.2f} ref {k1(R)(ids):.2f} | delta {f(ck)}")
    print(f"  domain-weighted rate delta: {f(cd, ' pt')}" + ("" if cd[0] < 0 else "  GUARD FAIL (not < 0)"))
    print("  specificity: " + " | ".join(f"{n} arm {x:.1f} ref {y:.1f} ({b[0]:+.1f} % [{b[1]:+.1f}, {b[2]:+.1f}])" + (f" GUARD FAIL (< -{TOL:g} %, P >= 0.95)" if bad(b) else "") for n, x, y, b in spec))
    for name, key in (("domain", lambda i: DOMAIN.get(i.split("/")[0], i.split("/")[0])), ("set", lambda i: i.split("/")[0])):
        for g in sorted({key(i) for i in ids}):
            s = [i for i in ids if key(i) == g]; x = boot(dl(0), s, n=2000)
            ni = name == "domain" and (x[2] if len(s) >= 20 else x[0]) > 3
            if ni: fail.append(f"non-inferiority ({g})")
            print(f"    {name} {g:7s} n={len(s):3d} arm {rt(A, 0)(s):5.2f} ref {rt(R, 0)(s):5.2f} delta {f(x)}" + (f"  NON-INFERIORITY FAIL ({'upper bound' if len(s) >= 20 else 'estimate'} > +3)" if ni else ""))
    print(f"  round-5 criterion (delta and standardised delta <= -1.0 with P >= 0.95, unsupported <= +1, length +-10 %, all guards): "
          + ("MET" if not fail else "not met: " + ", ".join(fail)) + " (coverage: arm_boot.py; Haiku re-judge and shuffled control: plan §6)")


for arm in sys.argv[1:]:
    compare(arm, REF)
    if os.environ.get("VS"): compare(arm, os.environ["VS"])
