#!/usr/bin/env python3
"""Decision-model MCQ judge (d3 family): one forward pass per question, no generation.

judge_d3.py MODEL_DIR DATA.jsonl OUT.jsonl [--limit N] [--device cuda:0] [--batch 8]
Rows of DATA: id, cand, s (summary), q, options (5, last = abstain), y (q38 thinking letter), key, trap.
Writes one row per question: id, cand, y, key, trap, pred, p (5 probabilities).
"""
import argparse, json, sys, time, collections

INSTR = ("只根據摘要作答。摘要沒有明確提供答案時必須選 E，不可猜測，也不可用常識補足。\n題目：{q}")
L = "ABCDE"


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(ca[k] * cb[k] for k in ca) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def report(rows):
    y = [r["y"] for r in rows]; p = [r["pred"] for r in rows]
    n = len(rows)
    print(f"n={n} agree {sum(a == b for a, b in zip(y, p)) / n:.3f} kappa {kappa(y, p):.3f}")
    # 3-way outcome the score uses: correct / abstain / wrong
    def v(a, r): return 0 if a == "E" else (1 if a == r["key"] else -1)
    vy = [v(r["y"], r) for r in rows]; vp = [v(r["pred"], r) for r in rows]
    print(f"3-way agree {sum(a == b for a, b in zip(vy, vp)) / n:.3f} kappa {kappa(vy, vp):.3f}")
    print(f"correct rate q38 {vy.count(1) / n:.3f} d3 {vp.count(1) / n:.3f} | wrong q38 {vy.count(-1) / n:.3f} d3 {vp.count(-1) / n:.3f}")
    ye = sum(a == "E" for a in y); pe = sum(a == "E" for a in p); both = sum(a == "E" and b == "E" for a, b in zip(y, p))
    print(f"abstain: q38 {ye} d3 {pe} both {both} | recall {both / max(ye, 1):.3f} precision {both / max(pe, 1):.3f}")
    # per (cand, id) score correlation: what the reward needs
    g = collections.defaultdict(lambda: [0, 0, 0])
    for r, a, b in zip(rows, vy, vp):
        if r.get("trap"): continue
        t = g[(r["cand"], r["id"])]; t[0] += a == 1; t[1] += b == 1; t[2] += 1
    xs = [t[0] / t[2] for t in g.values()]; ys = [t[1] / t[2] for t in g.values()]
    m = len(xs); mx = sum(xs) / m; my = sum(ys) / m
    cov = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    sx = sum((a - mx) ** 2 for a in xs) ** .5; sy = sum((b - my) ** 2 for b in ys) ** .5
    print(f"per-summary score: n={m} pearson {cov / (sx * sy + 1e-9):.3f} mean q38 {mx:.3f} d3 {my:.3f} mean|diff| {sum(abs(a - b) for a, b in zip(xs, ys)) / m:.3f}")
    by = collections.defaultdict(list)
    for r in rows: by[r["cand"].rsplit("-", 1)[-1] if "dom" not in r else r["dom"]].append(r)
    for d, rs in sorted(by.items()):
        print(f"  {d}: n={len(rs)} agree {sum(r['y'] == r['pred'] for r in rs) / len(rs):.3f} kappa {kappa([r['y'] for r in rs], [r['pred'] for r in rs]):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("data"); ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--qchunk", type=int, default=0, help="max questions per request (0 = all)")
    a = ap.parse_args()
    if a.report:
        report([json.loads(l) for l in open(a.out)]); return
    rows = [json.loads(l) for l in open(a.data)]
    groups = collections.OrderedDict()
    for r in rows: groups.setdefault((r["cand"], r["id"]), []).append(r)
    keys = list(groups)
    if a.limit: keys = keys[:: max(1, len(keys) // a.limit)][: a.limit]
    sys.path.insert(0, a.model)
    from d3q.load import load_d3
    t0 = time.time(); model = load_d3(a.model, device=a.device, batch_size=a.batch)
    print(f"loaded in {time.time() - t0:.0f}s", flush=True)
    out = open(a.out, "w"); res = []; t0 = time.time(); nq = 0; err = 0
    for gi, k in enumerate(keys):
        rs = groups[k]
        qs = {f"q{i}": {"type": "choice", "instructions": INSTR.format(q=r["q"]),
                        "criteria": {L[j]: o for j, o in enumerate(r["options"])}} for i, r in enumerate(rs)}
        names = list(qs); step = a.qchunk or len(names); ans = {}
        for c in range(0, len(names), step):
            ans.update(model.system_one(state="會議摘要：\n" + rs[0]["s"], questions={n: qs[n] for n in names[c:c + step]})["answers"])
        for i, r in enumerate(rs):
            x = ans[f"q{i}"]
            if "error" in x:
                err += 1; pred, p = "E", None
                if err < 4: print("ERR", x, flush=True)
            else:
                pr = x.get("probabilities") or x.get("probs") or {}
                pred = x.get("answer") or x.get("choice") or max(pr, key=pr.get)
                p = [round(float(pr.get(c, 0)), 4) for c in L] if pr else None
                if gi == 0 and i == 0: print("SAMPLE", json.dumps(x, ensure_ascii=False)[:400], flush=True)
            o = {kk: r[kk] for kk in ("id", "dom", "cand", "y", "key", "trap")}; o["pred"] = pred; o["p"] = p
            out.write(json.dumps(o, ensure_ascii=False) + "\n"); res.append(o)
        nq += len(rs)
        if gi % 50 == 0: out.flush(); print(f"{gi}/{len(keys)} q={nq} {nq / (time.time() - t0):.1f} q/s", flush=True)
    out.close(); dt = time.time() - t0
    print(f"done q={nq} err={err} {dt:.0f}s {nq / dt:.1f} q/s")
    report(res)


if __name__ == "__main__":
    main()
