"""2026-11-11 v4 gate: is there selectable signal between samples of one meeting? All samples answer the same questions, so the honest estimate is
split-half: pick the best sample on one half of the questions, read its advantage over the sample mean on the other half (0 = selection picks noise).
Reward r = correct - wrong per question. Usage: qa_var.py REPORT_DIR SET PREFIX SEED...   (reads REPORT_DIR/PREFIXs{SEED}-SET.json)"""
import json, random, statistics as st, sys
d, T, pf, seeds = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
runs = [{r["id"]: r for r in json.load(open(f"{d}/{pf}s{s}-{T}.json"))["rows"] if "v" in r and not r.get("missing")} for s in seeds]
ids = sorted(set.intersection(*[set(r) for r in runs])); gain, naive, mean, sd, cor = [], [], [], [], []
for i in ids:
    V = [r[i]["v"] for r in runs]; n = len(V[0]); m = [sum(v) / n for v in V]; mean.append(st.mean(m)); sd.append(st.pstdev(m)); naive.append(max(m) - st.mean(m)); cor.append(st.mean(sum(x == 1 for x in v) / n for v in V))
    g = []
    for rep in range(200):
        ix = list(range(n)); random.Random(rep).shuffle(ix); A, B = ix[:n // 2], ix[n // 2:]
        for a, b in ((A, B), (B, A)):
            sa = [sum(v[j] for j in a) for v in V]; k = max(range(len(V)), key=lambda z: sa[z]); sb = [sum(v[j] for j in b) / len(b) for v in V]; g.append(sb[k] - st.mean(sb))
    gain.append(st.mean(g))
se = st.pstdev(gain) / max(1, len(gain)) ** .5
print(f"{T} {pf} K={len(seeds)} sessions {len(ids)} | correct {st.mean(cor):.3f} reward {st.mean(mean):.3f} | sd between samples {st.mean(sd):.3f} | naive best-mean {st.mean(naive):.3f} | split-half gain {st.mean(gain):+.3f} ± {se:.3f} | sessions with gain>0.02: {sum(x > .02 for x in gain)}/{len(gain)}")
