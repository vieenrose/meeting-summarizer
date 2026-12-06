"""2026-11-11 paired bootstrap over meetings of the MCQ correct share (review of round mcq1: per-domain differences under 0.08-0.10 are noise;
pool the 3 dev domains, resample meetings). Usage: mcq_boot.py DIR A B [domains...]   reads DIR/{A}-{D}.json and DIR/{B}-{D}.json (qa_score_mcq.py)."""
import json, random, sys
d, A, B = sys.argv[1:4]; doms = sys.argv[4:] or ["msdev", "q12", "ali20"]; random.seed(0); pairs = []
for D in doms:
    r = [{x["id"]: x for x in json.load(open(f"{d}/{c}-{D}.json"))["rows"] if "v" in x} for c in (A, B)]
    for k in sorted(set(r[0]) & set(r[1])): pairs.append((r[0][k]["v"].count(1), r[1][k]["v"].count(1), r[0][k]["n"], r[0][k]["chars"], r[1][k]["chars"]))
f = lambda p: (sum(x[1] for x in p) - sum(x[0] for x in p)) / sum(x[2] for x in p)
bs = sorted(f(random.choices(pairs, k=len(pairs))) for _ in range(5000)); q = sum(x[2] for x in pairs)
print(f"{B} - {A} [{'+'.join(doms)}] meetings {len(pairs)} questions {q}: {sum(x[0] for x in pairs) / q:.3f} -> {sum(x[1] for x in pairs) / q:.3f} diff {f(pairs):+.3f} CI95 [{bs[125]:+.3f}, {bs[4875]:+.3f}] P(diff>0) {sum(b > 0 for b in bs) / 5000:.2f} | mean chars {sum(x[3] for x in pairs) / len(pairs):.0f} -> {sum(x[4] for x in pairs) / len(pairs):.0f}")
