"""2026-11-09 Self-distillation rows for Spark (rejection sampling): per session, among K own samples (spl2000 prompt, trimmed), keep the one the local 27B judge scores best: supported - 3*contradicted - unsupported, all four quarters anchored. Keep a session only if its best has <= MAXBAD contradicted share and beats its median sample.
Usage: spark_rft_rows.py OUT.jsonl --k 4 --maxbad 0.05 TAG:TRANSCRIPTS ... (samples runs/student/rft-TAG-sK, verdicts reports/spark/rft-TAG-sK.json)"""
import argparse, json, os, re, statistics
from collections import Counter, defaultdict
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("specs", nargs="+"); ap.add_argument("--k", type=int, default=4); ap.add_argument("--maxbad", type=float, default=0.05)
ap.add_argument("--len-range", default="1500 至 2000")
ap.add_argument("--filter-first", action="store_true", help="drop ineligible samples (span, maxbad, dup) before picking the best (round 3+)")
ap.add_argument("--maxbad-pct", type=float, default=0, help="domain-relative maxbad: max(maxbad, this percentile of the domain's sample contradicted shares)")
ap.add_argument("--unsup-w", type=float, default=1, help="weight of an unsupported sentence in the score (round 3+: 2)")
ap.add_argument("--noanchor-pen", type=float, default=0, help="subtract W per sentence without a timestamp anchor (round 3+)")
ap.add_argument("--cov-bonus", type=float, default=0, help="add W * share of 5-min transcript windows cited by supported sentences (coverage proxy, round 3+)")
ap.add_argument("--prefix", default="rft", help="sample dirs runs/student/PREFIX-TAG-sK")
ap.add_argument("--max-unparsed", type=float, default=1.0, help="ignore a sample whose share of unjudged sentences exceeds this")
ap.add_argument("--dedup", action="store_true", help="drop outputs repeating a sentence (anchor ignored), round 2+")
a = ap.parse_args()
CTS = re.compile(r"^\[(\d+(?::\d+)+)\]", re.M); CAN = re.compile(r"\[(\d+(?::\d+)+)\]")
csec = lambda t: sum(int(x) * 60 ** i for i, x in enumerate(reversed(t.split(":"))))


def cov(rs, tx):
    """Share of 5-min windows of the transcript cited by at least one supported sentence."""
    ts = [csec(t) for t in CTS.findall(tx)]
    if not ts:
        return 0.0
    t0, n = min(ts), (max(ts) - min(ts)) // 300 + 1
    hit = {(csec(m) - t0) // 300 for r in rs if r["verdict"] == "supported" for m in CAN.findall(r["sentence"])[:1]}
    return len({h for h in hit if 0 <= h < n}) / n
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../eval/onepass_summary.py"), encoding="utf-8").read()
PROMPT = re.search(r'PROMPT_PROSE_500F = """(.*?)"""', src, re.S).group(1).replace("350 至 450", a.len_range)
TS = re.compile(r"^\[(\d+(?::\d+)+)\]", re.M); AN = re.compile(r"\[(\d+(?::\d+)+)\]")
sec = lambda t: sum(int(x) * 60 ** i for i, x in enumerate(reversed(t.split(":"))))
st = Counter(); lens = []; out = open(a.out, "w", encoding="utf-8")
for spec in a.specs:
    tag, tr = spec.split(":")
    verd = defaultdict(list)
    for k in range(a.k):
        f = f"reports/spark/{a.prefix}-{tag}-s{k}.json"
        if os.path.exists(f):
            for r in json.load(open(f))["rows"]:
                verd[(r["id"], k)].append(r)
    sess = []
    for sid in json.load(open(f"data/split_rft_{tag}.json"))["heldout"]:
        TX = open(f"{tr}/{sid}.txt", encoding="utf-8").read()
        tx = open(f"{tr}/{sid}.txt", encoding="utf-8").read(); ts = [sec(t) for t in TS.findall(tx)]; t0, span = min(ts), max(1, max(ts) - min(ts) + 1)
        cands = []
        for k in range(a.k):
            rs = verd.get((sid, k)); p = f"runs/student/{a.prefix}-{tag}-s{k}/{sid}.json"
            if not rs or not os.path.exists(p):
                continue
            v = Counter(r["verdict"] for r in rs)
            if v["unparsed"] / len(rs) > a.max_unparsed:
                st["unjudged_sample"] += 1; continue
            q = {min(3, (sec(m.group(1)) - t0) * 4 // span) for r in rs if (m := AN.search(r["sentence"]))}
            score = v["supported"] - 3 * v["contradicted"] - a.unsup_w * v["unsupported"] + a.cov_bonus * cov(rs, TX) - a.noanchor_pen * sum(1 for r in rs if not AN.search(r["sentence"]))
            cands.append((score, len(q) == 4, v["contradicted"] / len(rs), json.load(open(p, encoding="utf-8"))["prose"]))
        sess.append((sid, tx, cands))
    mb = a.maxbad
    if a.maxbad_pct:
        allc = sorted(c[2] for _, _, cs in sess for c in cs)
        if allc:
            mb = max(a.maxbad, allc[min(len(allc) - 1, int(a.maxbad_pct / 100 * len(allc)))])
        print(f"{tag}: maxbad {mb:.3f}")
    for sid, tx, cands in sess:
        if not cands:
            st["no_sample"] += 1; continue
        if a.filter_first:
            dup = lambda p: len(set(ss := [AN.sub("", x).strip() for x in re.split(r"[。.!?！？]", p) if x.strip()])) < len(ss)
            el = [c for c in cands if c[1] and c[2] <= mb and not (a.dedup and dup(c[3]))]
            if not el:
                st["no_eligible"] += 1; continue
            best = max(el, key=lambda c: c[0])
            if best[0] <= statistics.median(c[0] for c in cands) and len(cands) > 1:
                st["no_margin"] += 1; continue
            lens.append((len(tx), len(best[3])))
            out.write(json.dumps({"session": sid, "messages": [{"role": "user", "content": PROMPT.format(tx=tx)}, {"role": "assistant", "content": best[3]}], "loss_turns": [1]}, ensure_ascii=False) + "\n")
            st[f"rows_{tag}"] += 1; continue
        best = max(cands, key=lambda c: (c[1], c[0]))
        if not best[1]:
            st["no_full_span"] += 1; continue
        if best[2] > mb:
            st["too_contradicted"] += 1; continue
        if best[0] <= statistics.median(c[0] for c in cands) and len(cands) > 1:
            st["no_margin"] += 1; continue
        if a.dedup:
            ss = [AN.sub("", x).strip() for x in best[3].split("。") if x.strip()]
            if len(set(ss)) < len(ss):
                st["dup_sentences"] += 1; continue
        lens.append((len(tx), len(best[3])))
        out.write(json.dumps({"session": sid, "messages": [{"role": "user", "content": PROMPT.format(tx=tx)}, {"role": "assistant", "content": best[3]}], "loss_turns": [1]}, ensure_ascii=False) + "\n")
        st[f"rows_{tag}"] += 1
print(dict(st))
if lens:
    for i, name in ((0, "transcript chars"), (1, "target chars")):
        q = sorted(x[i] for x in lens); print(name, "p10/p50/p90/max", *(q[min(len(q) - 1, int(f * len(q)))] for f in (.1, .5, .9)), q[-1])
