#!/usr/bin/env python3
"""d3-turbo sentence judge: supported / contradicted / unsupported for each sentence of a prose summary against the
transcript excerpt around its anchors (same excerpt rules as eval/judge_prose_tx.py), one forward pass, no generation.

judge_prose_d3.py --candidate DIR --split SPLIT.json --transcripts DIR --out OUT.json [--retrieve-uncited]
                  [--ref Q38_CONTR.json]   # print agreement with the q38 verdicts of the same candidate
Output rows: {id, sentence, verdict, p:[supported, contradicted, unsupported]} (same keys as judge_prose_tx + p).
Run: CUDA_VISIBLE_DEVICES=N ~/.venvs/d3/bin/python eval/judge_prose_d3.py ...   (model /home/luigi/models/d3-turbo-NVFP4)
"""
import argparse, collections, json, os, re, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from summarizer.ingest import parse_line, resolve_citation  # noqa: E402

SPAN_BEFORE, SPAN_AFTER, MAX_LINES = 30, 150, 120
CITE = re.compile(r"[\[［]([\d:,\s]+)[\]］]")
V = ["supported", "contradicted", "unsupported"]
INSTR = ("你是嚴格的事實查核員。上面是會議逐字稿的片段（語音辨識結果，可能有錯字、同音字），請查核下面這句會議紀要。\n"
         "句子：{s}\n"
         "逐字稿的同音字、辨識錯字視為相同。A=全部事實都有依據；B=至少一處與片段矛盾（數字或結果錯誤、張冠李戴、把建議寫成決議、把保留寫成通過）；"
         "C=沒有矛盾，但至少一個具體事實在片段中找不到依據。")
BIN_INSTR = ("上面是會議逐字稿的片段（語音辨識，同音字、錯字視為相同）。句子：{s}\n"
             "逐字稿片段中是否有與這句話不符的內容？特別檢查數字、金額、日期、人名、機關、誰說了什麼（是否張冠李戴）、通過或保留。")
BIN_CRIT = {"A": "沒有不符：句子的事實與片段一致，或片段沒有提到", "B": "有不符：片段明確顯示句子的數字、人物、機關或結果是錯的"}
CRIT = {"A": "supported：全部有依據", "B": "contradicted：與片段矛盾", "C": "unsupported：片段中找不到依據"}


def sentences(prose):
    return [p.strip() for p in re.split(r"(?<=[。！？])", prose.replace("\n", "")) if len(re.sub(CITE, "", p).strip()) >= 8]


def excerpt(sentence, lines):
    idx = [i for g in CITE.findall(sentence) for ts in g.split(",") if (i := resolve_citation(ts.strip(), lines)) is not None]
    if not idx:
        return None
    t0, t1 = lines[min(idx)].start_s - SPAN_BEFORE, lines[max(idx)].start_s + SPAN_AFTER
    return "\n".join([l.render() for l in lines if t0 <= l.start_s <= t1][:MAX_LINES])


def bigrams(t):
    t = re.sub(r"[\s，。、；：！？「」（）()\[\]\d:,]", "", t)
    return {t[i:i + 2] for i in range(len(t) - 1)}


def retrieve(sentence, lines, k=3):
    sb = bigrams(re.sub(CITE, "", sentence))
    if not sb:
        return None
    sc = sorted(((len(sb & bigrams(l.render())) / (1 + len(bigrams(l.render())) ** 0.5), i) for i, l in enumerate(lines)), reverse=True)[:k]
    keep = set()
    for s, i in sc:
        if s > 0:
            t0, t1 = lines[i].start_s - SPAN_BEFORE, lines[i].start_s + SPAN_BEFORE
            keep |= {j for j, l in enumerate(lines) if t0 <= l.start_s <= t1}
    return "\n".join(lines[j].render() for j in sorted(keep))[:6000] or None


def kappa(a, b):
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(ca[k] * cb[k] for k in ca) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def compare(rows, ref):
    q = {(r["id"], r["sentence"]): r["verdict"] for r in ref if r["verdict"] in V}
    pairs = [(q[(r["id"], r["sentence"])], r) for r in rows if (r["id"], r["sentence"]) in q and r.get("p")]
    y = [a for a, _ in pairs]; d = [r["verdict"] for _, r in pairs]; n = len(pairs)
    print(f"vs q38: n={n} agree {sum(a == b for a, b in zip(y, d)) / n:.3f} kappa {kappa(y, d):.3f}")
    print("q38 share", {k: round(y.count(k) / n, 3) for k in V}, "| d3 share", {k: round(d.count(k) / n, 3) for k in V})
    for k in V:
        tp = sum(a == k and b == k for a, b in zip(y, d)); print(f"  {k}: precision {tp / max(1, d.count(k)):.3f} recall {tp / max(1, y.count(k)):.3f}")
    # contradicted: threshold on p(B) tuned on even meetings, checked on odd (split by meeting)
    ids = sorted({r["id"] for _, r in pairs}); half = {i: j % 2 for j, i in enumerate(ids)}
    def pr(sel, t):
        tp = fp = fn = 0
        for a, r in pairs:
            if not sel(r["id"]): continue
            pos = r["p"][1] >= t; tp += pos and a == "contradicted"; fp += pos and a != "contradicted"; fn += (not pos) and a == "contradicted"
        return tp / max(1, tp + fp), tp / max(1, tp + fn)
    f1 = lambda p, r: 2 * p * r / max(1e-9, p + r)
    for tune, test in ((0, 1), (1, 0)):
        t = max((x / 20 for x in range(1, 20)), key=lambda t: f1(*pr(lambda i: half[i] == tune, t)))
        p, r = pr(lambda i: half[i] == test, t)
        print(f"  contradicted via p(B)>={t:.2f} (tuned on half {tune}) -> half {test}: precision {p:.3f} recall {r:.3f}")
    ys = {i: [0, 0] for i in ids}
    for a, r in pairs:
        ys[r["id"]][0] += a == "contradicted"; ys[r["id"]][1] += r["verdict"] == "contradicted"
    xs, zs = [v[0] for v in ys.values()], [v[1] for v in ys.values()]; mx, mz = sum(xs) / len(xs), sum(zs) / len(zs)
    c = sum((a - mx) * (b - mz) for a, b in zip(xs, zs)); s = (sum((a - mx) ** 2 for a in xs) * sum((b - mz) ** 2 for b in zs)) ** .5
    print(f"  contradicted count per meeting: n={len(xs)} pearson {c / (s + 1e-9):.3f} mean q38 {mx:.2f} d3 {mz:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True); ap.add_argument("--split", required=True); ap.add_argument("--transcripts", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--retrieve-uncited", action="store_true")
    ap.add_argument("--ref"); ap.add_argument("--binary", action="store_true"); ap.add_argument("--model", default="/home/luigi/models/d3-turbo-NVFP4")
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    jobs = []
    for sid in json.load(open(a.split))["heldout"]:
        p = os.path.join(a.candidate, sid + ".json")
        if not os.path.exists(p): continue
        prose = json.load(open(p, encoding="utf-8")).get("prose", "")
        lines = [parse_line(l) for l in open(os.path.join(a.transcripts, sid + ".txt"), encoding="utf-8").read().splitlines() if l.strip()]
        for s in sentences(prose):
            jobs.append((sid, s, excerpt(s, lines) or (retrieve(s, lines) if a.retrieve_uncited else None)))
    sys.path.insert(0, a.model)
    from d3q.load import load_d3
    model = load_d3(a.model, device=a.device, batch_size=a.batch)
    rows = []; t0 = time.time(); err = 0
    for k, (sid, s, ex) in enumerate(jobs):
        if ex is None:
            rows.append({"id": sid, "sentence": s, "verdict": "uncited"}); continue
        x = model.system_one(state="逐字稿片段：\n" + ex, questions={"q0": {"type": "choice", "instructions": (BIN_INSTR if a.binary else INSTR).format(s=s), "criteria": BIN_CRIT if a.binary else CRIT}})["answers"]["q0"]
        if "error" in x:
            err += 1; rows.append({"id": sid, "sentence": s, "verdict": "unparsed"}); continue
        pr = x.get("probabilities") or x.get("probs") or {}
        p = [float(pr.get(c, 0)) for c in "ABC"]
        if a.binary: p = [p[0], p[1], 0.0]
        v = V["ABC".index(x.get("answer") or "ABC"[p.index(max(p))])]
        if a.binary: v = "contradicted" if v == "contradicted" else "supported"
        rows.append({"id": sid, "sentence": s, "verdict": v, "p": [round(z, 4) for z in p]})
        if k % 200 == 0: print(f"{k}/{len(jobs)} {(k + 1) / (time.time() - t0):.1f}/s", flush=True)
    judged = [r for r in rows if r["verdict"] in V]; n = max(1, len(judged)); sess = len({r["id"] for r in rows}) or 1
    print(f"{a.candidate}: n={sess} sentences {len(rows)} judged {len(judged)} err {err} " +
          " ".join(f"{k} {sum(r['verdict'] == k for r in judged) / n:.0%}" for k in V) +
          f" | contradicted/session {sum(r['verdict'] == 'contradicted' for r in judged) / sess:.2f} | {time.time() - t0:.0f}s")
    json.dump({"candidate": a.candidate, "rows": rows}, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if a.ref: compare(rows, json.load(open(a.ref))["rows"])


if __name__ == "__main__":
    main()
