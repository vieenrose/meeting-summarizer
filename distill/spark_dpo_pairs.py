"""2026-11-09 On-policy DPO pairs for Spark from the RFT samples (K own samples per session, judged sentence by sentence by
the local 27B). Per session: chosen = best sample, rejected = worst, by score supported - 3*contradicted - unsupported;
kept if the score gap >= --gap and the chosen has a lower contradicted share. Samples with > --max-unparsed unjudged
sentences are ignored (rft1 judge timeouts). Rows for distill/dpo_masked.py: the loss covers the supported sentences of the
chosen and the contradicted/unsupported sentences of the rejected, so good sentences shared by both are not pushed down.
Usage: spark_dpo_pairs.py OUT.jsonl --k 4 --prefix rft TAG:TRANSCRIPTS ..."""
import argparse, json, os, re
from collections import Counter

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("specs", nargs="+")
ap.add_argument("--k", type=int, default=4); ap.add_argument("--prefix", default="rft"); ap.add_argument("--gap", type=float, default=3)
ap.add_argument("--max-unparsed", type=float, default=0.1); ap.add_argument("--len-range", default="1500 至 2000")
ap.add_argument("--cov-gate", type=float, default=None, help="keep a pair only if chosen coverage >= rejected coverage + this (dpo3: 0)")
ap.add_argument("--cov-bonus", type=float, default=0, help="add W * share of 5-min transcript windows cited by supported sentences (coverage proxy, round 3+)")
a = ap.parse_args()
CTS = re.compile(r"^\[(\d+(?::\d+)+)\]", re.M); CAN = re.compile(r"\[(\d+(?::\d+)+)\]")
csec = lambda t: sum(int(x) * 60 ** i for i, x in enumerate(reversed(t.split(":"))))


def cov(rs, tx):
    """Share of 5-min windows of the transcript cited by at least one supported sentence."""
    ts = [csec(t) for t in CTS.findall(tx)]
    if not ts:
        return 0.0
    t0, n = min(ts), (max(ts) - min(ts)) // 300 + 1
    hit = {(csec(m) - t0) // 300 for r in rs if r["verdict"] == "supported" for m in CAN.findall(r["sentence"])}
    return len({h for h in hit if 0 <= h < n}) / n
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../eval/onepass_summary.py"), encoding="utf-8").read()
PROMPT = re.search(r'PROMPT_PROSE_500F = """(.*?)"""', src, re.S).group(1).replace("350 至 450", a.len_range)
st = Counter(); out = open(a.out, "w", encoding="utf-8")


def parts(prose, verdict, bad):
    """Split exactly like judge_prose_tx.sentences (pieces concatenate back to the prose); flag pieces to train on."""
    res = []
    for p in re.split(r"(?<=[。！？])", prose):
        v = verdict.get(p.replace("\n", "").strip())
        res.append([p, int(v in (("contradicted", "unsupported") if bad else ("supported",)))])
    return res


for spec in a.specs:
    tag, tr = spec.split(":")
    rows = {}
    for k in range(a.k):
        f = f"reports/spark/{a.prefix}-{tag}-s{k}.json"
        if os.path.exists(f):
            for r in json.load(open(f))["rows"]:
                rows.setdefault((r["id"], k), []).append(r)
    for sid in json.load(open(f"data/split_rft_{tag}.json"))["heldout"]:
        TX = open(f"{tr}/{sid}.txt", encoding="utf-8").read()
        cands = []
        for k in range(a.k):
            rs = rows.get((sid, k)); p = f"runs/student/{a.prefix}-{tag}-s{k}/{sid}.json"
            if not rs or not os.path.exists(p):
                continue
            v = Counter(r["verdict"] for r in rs)
            if v["unparsed"] / len(rs) > a.max_unparsed:
                st["unjudged_sample"] += 1; continue
            cv = cov(rs, TX); score = v["supported"] - 3 * v["contradicted"] - v["unsupported"] + a.cov_bonus * cv
            cands.append((score, v["contradicted"] / len(rs), {r["sentence"]: r["verdict"] for r in rs},
                          json.load(open(p, encoding="utf-8"))["prose"], cv))
        if len(cands) < 2:
            st["lt2_samples"] += 1; continue
        cands.sort(key=lambda c: c[0])
        lo, hi = cands[0], cands[-1]
        if hi[0] - lo[0] < a.gap or hi[1] >= lo[1]:
            st["small_gap"] += 1; continue
        if a.cov_gate is not None and hi[4] < lo[4] + a.cov_gate:
            st["chosen_less_coverage"] += 1; continue
        cp, rp = parts(hi[3], hi[2], False), parts(lo[3], lo[2], True)
        if not any(f for _, f in cp) or not any(f for _, f in rp):
            st["no_loss_span"] += 1; continue
        tx = open(f"{tr}/{sid}.txt", encoding="utf-8").read()
        out.write(json.dumps({"session": sid, "domain": tag, "prompt": [{"role": "user", "content": PROMPT.format(tx=tx)}],
                              "c_parts": cp, "r_parts": rp, "gap": hi[0] - lo[0]}, ensure_ascii=False) + "\n")
        st[f"pairs_{tag}"] += 1
print(dict(st))
