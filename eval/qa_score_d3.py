"""2026-11-12 fast MCQ score with a decision model (d3-turbo): same inputs and output JSON as qa_score_mcq.py, no generation.
The answerer sees only the summary; one request per summary scores all its questions. Abstain (E) when p(E) >= --pe
(0.3 calibrated on 22 held-out meetings: removes the +0.02 correct-rate bias vs q38 thinking, kappa 0.906).
Use for training reward / pair mining; q38 thinking (qa_score_mcq.py, QA_THINK=1) stays the final evaluation.
Usage: qa_score_d3.py QA_MCQ_DIR CANDIDATE_DIR OUT_JSON [more triples ...] [--pe 0.3] [--cut N] [--qchunk N]
Run with ~/.venvs/d3/bin/python."""
import argparse, json, os, re, sys, time
import torch

ap = argparse.ArgumentParser(); ap.add_argument("jobs", nargs="+", help="QA_DIR CAND_DIR OUT_JSON, repeated")
ap.add_argument("--model-dir", default="/home/luigi/models/d3-turbo-NVFP4"); ap.add_argument("--device", default="cuda:0")
ap.add_argument("--pe", type=float, default=0.3); ap.add_argument("--cut", type=int, default=0); ap.add_argument("--qchunk", type=int, default=0)
a = ap.parse_args()
assert len(a.jobs) % 3 == 0, "arguments come in triples: QA_DIR CAND_DIR OUT_JSON"
INSTR = "只根據摘要作答。摘要沒有明確提供答案時必須選 E，不可猜測，也不可用常識補足。\n題目：{q}"
L = "ABCDE"
sys.path.insert(0, a.model_dir)
from d3q.load import load_d3
model = load_d3(a.model_dir, device=a.device)


def one(qa, cand, f):
    d = json.load(open(f"{qa}/{f}", encoding="utf-8")); qs = d["questions"]; c = f"{cand}/{f}"
    if not qs: return None
    base = {"id": d["id"], "n": sum(not x.get("trap") for x in qs), "slice": [x["slice"] for x in qs], "slices": d["slices"], "trap": [bool(x.get("trap")) for x in qs]}
    if not os.path.exists(c): return {**base, "missing": True, "v": [0] * len(qs), "chars": 0}
    s = json.load(open(c, encoding="utf-8")); s = s.get("prose") or s.get("display") or s.get("raw") or ""
    if a.cut: s = s[:a.cut]
    chars = len(re.sub(r"\[\d+(?::\d+)+\]|\s|#|-", "", s))
    if not s.strip(): return {**base, "v": [0] * len(qs), "answers": ["E"] * len(qs), "chars": 0}
    req = {f"q{i}": {"type": "choice", "instructions": INSTR.format(q=x["q"]), "criteria": dict(zip(L, x["options"]))} for i, x in enumerate(qs)}
    names = list(req); step = a.qchunk or len(names); out = {}
    for k in range(0, len(names), step):
        out.update(model.system_one(state="會議摘要：\n" + s, questions={n: req[n] for n in names[k:k + step]})["answers"])
        if a.qchunk: torch.cuda.empty_cache()   # 2026-11-16: beside 2 Bolt servers (~20 GB free) the cached blocks of one long summary starve the next
    ans = []
    for i in range(len(qs)):
        p = out[f"q{i}"].get("probabilities")
        if not p: return {"id": d["id"], "unparsed": True, "error": str(out[f"q{i}"])[:200]}
        ans.append("E" if p.get("E", 0) >= a.pe else max("ABCD", key=lambda l: p.get(l, 0)))
    return {**base, "v": [1 if y == x["key"] else 0 if y == "E" else -1 for x, y in zip(qs, ans)], "answers": ans, "chars": chars}


for j in range(0, len(a.jobs), 3):
    qa, cand, outp = a.jobs[j:j + 3]; t0 = time.time()
    rows = [r for r in (one(qa, cand, f) for f in sorted(os.listdir(qa))) if r]
    ok = [r for r in rows if "v" in r]; N = sum(r["n"] for r in ok) or 1; th = [[], [], []]
    cv = [v for r in ok for v, t in zip(r["v"], r["trap"]) if not t]; tv = [v for r in ok for v, t in zip(r["v"], r["trap"]) if t]; sh = lambda k: cv.count(k) / N
    for r in ok:
        for v, s, t in zip(r["v"], r["slice"], r["trap"]):
            if not t: th[min(2, s * 3 // r["slices"])].append(v == 1)
    res = {"candidate": cand, "judge": os.path.basename(a.model_dir), "pe": a.pe, "n": len(ok), "unparsed": len(rows) - len(ok), "questions": N, "correct": sh(1), "wrong": sh(-1), "abstain": sh(0), "net": sh(1) - sh(-1) / 3,
           "by_third": [sum(t) / max(1, len(t)) for t in th], "traps": len(tv), "trap_false": tv.count(-1) / max(1, len(tv)),
           "correct_per_1000": 1000 * cv.count(1) / (sum(r["chars"] for r in ok) or 1), "median_chars": sorted(r["chars"] for r in ok)[len(ok) // 2] if ok else 0, "rows": rows}
    res["items"] = [{"id": r["id"], "v": r["v"], "trap": r["trap"]} for r in ok]
    json.dump(res, open(outp, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"d3 {cand}: n={res['n']} q={N} correct {res['correct']:.2f} wrong {res['wrong']:.2f} abstain {res['abstain']:.2f} net {res['net']:.2f} | thirds {'/'.join(f'{x:.2f}' for x in res['by_third'])} | per1000 {res['correct_per_1000']:.1f} chars {res['median_chars']} | traps {res['traps']} false {res['trap_false']:.2f} | unparsed {res['unparsed']} | {time.time() - t0:.0f}s", flush=True)
