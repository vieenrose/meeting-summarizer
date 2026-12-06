"""2026-11-16 round 5 (docs/v5-round5-plan.md §3.3): alternatives for the contradicted sentences of the on-policy rollouts.
For every contradicted unit of reports/v5_contr_lu/{tag}-{dom}-s{seed}.json (rollouts of scripts/v5_op5_gen.sh):
prefix = exact user prompt of the part (runs/v5parts/{tag}-{dom}-s{seed}.prompts/{part}.txt) + the model's own output up to that
sentence; K one-sentence continuations at T 1.0 from the same policy (llama-server, /completion, no grammar: as rounds 1-4), each
judged by q38 against the part transcript (same prompt/excerpt as eval/judge_prose_tx.py). The rejected unit itself is re-judged
with the WIDE excerpt (eval/wide_excerpt.py, inside the part = what the model read): `wide` = supported AND `wide_far` (its `why`
quotes a timestamp outside the cited window) means the unit was only cited at the wrong place; v5_op5_pairs.py drops it (a window
artefact is not an error to train away). `wide` = supported on the SAME passage is judge leniency (2nd plan review: 4 of 9 such
flips were real binding errors): the unit stays a rejected candidate and the Haiku agreement filter arbitrates.
Generalises v5_sent_g0.py: reads the reports directly, all domains, resumable (appends; skips keys already written), generation
is sequential and sorted by part so that the server reuses its prompt cache, judging runs in a thread pool.
Output rows: {session, dom, seed, pos, prompt, prefix, rejected, v0 (verdict of the report), alts, verdicts, wide}  (same fields as data/v5/sent_pairs_r3.jsonl).
Usage: v5_op5_alts.py OUT.jsonl [--tag op5] [--n 32] [--doms a,b] [--seeds 1,2,3,4] [--k 8] [--bolt URL] [--judge URL/v1]
                                [--jpar 4] [--shard i/m] [--limit N] [--verdict contradicted[,unsupported]] [--contr reports/v5_contr_lu] [--no-wide] [--prefilter]
"""
import argparse, json, os, re, sys, zlib
from concurrent.futures import ThreadPoolExecutor
import collections
import requests
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval"))
import judge_prose_tx as J  # noqa: E402
import wide_excerpt as W  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--tag", default="op5"); ap.add_argument("--n", type=int, default=32)
ap.add_argument("--doms", default="moneyshow,aishell4,alimeeting,ivod,ivodL60k"); ap.add_argument("--seeds", default="1,2,3,4")
ap.add_argument("--k", type=int, default=8); ap.add_argument("--bolt", default="http://127.0.0.1:8794"); ap.add_argument("--judge", default="http://127.0.0.1:8791/v1")
ap.add_argument("--jpar", type=int, default=4); ap.add_argument("--shard", default="0/1"); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--verdict", default="contradicted", help="verdict of the sentences to resample (comma list)")
ap.add_argument("--contr", default="reports/v5_contr_lu", help="reports of scripts/v5_op5_contr.sh (line-bounded units, titles not judged)")
ap.add_argument("--no-wide", action="store_true", help="skip the wide-excerpt verdict of the rejected unit (field `wide`)")
ap.add_argument("--prefilter", action="store_true", help="judge only the alternatives that pass the deterministic pair filters (verdict `skipped` otherwise); G1 is then a lower bound")
a = ap.parse_args()
chat = J.client(a.judge, "q38", 300)
norm = lambda s: re.sub(r"\s+", "", s)
SH, SM = map(int, a.shard.split("/")); WANT = set(a.verdict.split(","))


def locate(text, sent):
    """(start, end) of the judged sentence in the raw output: its last 12 non-space chars, start = after the previous 。 or newline
    (so a title glued to the first sentence by sentences() stays in the prefix)."""
    tail = norm(sent)[-12:]
    flat, idx = [], []
    for i, ch in enumerate(text):
        if not ch.isspace():
            flat.append(ch); idx.append(i)
    j = "".join(flat).find(tail)
    if j < 0 or "".join(flat).find(tail, j + 1) >= 0:   # absent or ambiguous
        return None
    end = idx[j + len(tail) - 1] + 1
    st = max(text.rfind("。", 0, end - 1), text.rfind("\n", 0, end - 1)) + 1
    return st, end


TX = {}
def judge(sid, dom, sent, wide=False):
    """wide: cited window + the windows retrieved for each clause, inside the PART transcript (= what the model read)."""
    if (dom, sid) not in TX:
        tx = open(f"data/v5/n{a.n}k/{dom}/transcripts/{sid}.txt", encoding="utf-8").read().splitlines()
        TX[(dom, sid)] = [J.parse_line(x) for x in tx if x.strip()]
    lines = TX[(dom, sid)]
    ex = W.wide(sent, lines) if wide else J.excerpt(sent, lines) or J.retrieve(sent, lines)
    for _ in range(3):
        rep = chat([{"role": "user", "content": J.PROMPT.format(excerpt=ex, sentence=sent)}])
        f = re.findall(r"\{[^{}]*\"verdict\"[^{}]*\}", rep)
        try:
            v = json.loads(f[-1])
            return (v["verdict"], v.get("why", ""), far(sent, lines, v.get("why", ""))) if wide else v["verdict"]
        except Exception:
            pass
    return ("unparsed", "", False) if wide else "unparsed"


TS = re.compile(r"(?<![\d:])(\d{1,2}(?::\d{2}){1,2})(?![\d:])")
def far(sent, lines, why):
    """True when the wide verdict quotes a timestamp OUTSIDE the cited window of the sentence: the evidence is elsewhere in the
    part (window artefact). False = the wide judge read the same passage as the narrow one and was only more lenient."""
    cited = W.cited_times(sent, lines)
    if not cited:
        return False
    sec = lambda t: sum(int(x) * 60 ** i for i, x in enumerate(reversed(t.split(":"))))
    return any(all(not (c - J.SPAN_BEFORE - 5 <= sec(t) <= c + J.SPAN_AFTER + 5) for c in cited) for t in TS.findall(why))


NUM = re.compile(r"\d|[一二三四五六七八九十百千萬億兩]{2,}|[一二三四五六七八九十兩半][成倍趴%％]")   # = eval/dp_boot.py
CIT1 = re.compile(r"\[(\d{1,2}(?::\d{2}){1,2})\]")
def eligible(rej, alt):
    """--prefilter: the deterministic filters of v5_op5_pairs.py (defaults), applied BEFORE the judge to save its calls."""
    body = lambda s: J.CITE.sub("", s).strip().rstrip("。")
    rb, xb = body(rej), body(alt)
    if not xb or xb == rb or not 0.7 <= len(xb) / max(1, len(rb)) <= 1.3:
        return False
    if NUM.search(rb) and not NUM.search(xb):
        return False
    sec = lambda t: sum(int(x) * 60 ** i for i, x in enumerate(reversed(t.split(":"))))
    tr, tx = CIT1.findall(rej), CIT1.findall(alt)
    if tr and (not tx or abs(sec(tx[0]) - sec(tr[0])) > 30):
        return False
    d = list(range(len(xb) + 1))
    for i, p_ in enumerate(rb, 1):
        p, d[0] = d[0], i
        for j, q in enumerate(xb, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (p_ != q))
    return d[-1] / max(len(xb), len(rb)) <= 0.5


done = set()
if os.path.exists(a.out):
    for l in open(a.out, encoding="utf-8"):
        r = json.loads(l); done.add((r["dom"], r["session"], r["seed"], r["pos"]))

cands, miss = [], 0
for dom in a.doms.split(","):
    for s in map(int, a.seeds.split(",")):
        C = f"{a.tag}-{dom}-s{s}"; pc = f"{a.contr}/{C}.json"
        if not os.path.exists(pc):
            print("no report", pc, file=sys.stderr); continue
        bad = {}
        for x in json.load(open(pc))["rows"]:
            if x["verdict"] in WANT:
                bad.setdefault(x["id"], []).append((x["sentence"], x["verdict"]))
        for sid, sents in bad.items():
            if zlib.crc32(sid.split("__p")[0].encode()) % SM != SH:   # shard by meeting
                continue
            o = json.load(open(f"runs/v5parts/{C}/{sid}.json")); text = (o["plan"] + "\n\n" if o.get("plan") else "") + o["prose"]
            prompt = open(f"runs/v5parts/{C}.prompts/{sid}.txt", encoding="utf-8").read()
            for b, v0 in sents:
                loc = locate(text, b)
                if not loc:
                    miss += 1; continue
                if re.search(r"(?m)^#+\s*(?:決定|待辦)\s*$", text[:loc[0]]):
                    continue   # 2026-11-16 user: the format has no 決定 / 待辦 lists any more, their items are not training units
                if (dom, sid, s, loc[0]) not in done:
                    cands.append(dict(session=sid, dom=dom, seed=s, pos=loc[0], prompt=[{"role": "user", "content": prompt}],
                                      prefix=text[:loc[0]], rejected=text[loc[0]:loc[1]], v0=v0))
cands.sort(key=lambda c: (c["dom"], c["session"], c["seed"], c["pos"]))   # same prompt consecutively -> prompt cache
if a.limit:
    cands = cands[:: max(1, len(cands) // a.limit)][:a.limit]
print(f"candidates {len(cands)} (already done {len(done)}, not located {miss})", flush=True)

TPL = {}
def gen(c):
    key = (c["dom"], c["session"])
    if key not in TPL:
        TPL.clear(); TPL[key] = requests.post(f"{a.bolt}/apply-template", json={"messages": c["prompt"]}).json()["prompt"]
    alts = []
    for k in range(a.k):
        o = requests.post(f"{a.bolt}/completion", json={"prompt": TPL[key] + c["prefix"], "n_predict": 160, "temperature": 1.0, "seed": 1000 + k,
                                                         "stop": ["。", "\n"], "cache_prompt": True}, timeout=3600).json()
        t = o["content"].strip()
        if t and len(t) >= 6:
            alts.append(t + ("。" if o.get("stopping_word") == "。" else ""))
    return list(dict.fromkeys(alts))


res = []
with open(a.out, "a", encoding="utf-8") as f, ThreadPoolExecutor(a.jpar) as ex:
    pend = []
    def flush(block):
        while pend and (block or all(x.done() for x in pend[0][1])):
            c, futs, fw = pend.pop(0); c["verdicts"] = [x.result() for x in futs]
            if fw: c["wide"], c["wide_why"], c["wide_far"] = fw.result()
            res.append(c); f.write(json.dumps(c, ensure_ascii=False) + "\n"); f.flush()
    for c in cands:
        c["alts"] = gen(c); c["pf"] = bool(a.prefilter)   # pf rows are excluded from G1 (their verdicts are a lower bound)
        skip = ex.submit(lambda: "skipped")   # --prefilter: an alternative no filter of v5_op5_pairs.py would keep is not judged
        pend.append((c, [ex.submit(judge, c["session"], c["dom"], x) if not a.prefilter or eligible(c["rejected"], x) else skip for x in c["alts"]],
                     None if a.no_wide else ex.submit(judge, c["session"], c["dom"], c["rejected"], True)))
        flush(len(pend) > 4 * a.jpar)   # bounded backlog: generation waits for the judge
    while pend:
        flush(True)

wv = collections.Counter(x.get("wide") for x in res); print(f"rejected re-judged with the wide excerpt: {dict(wv)}")
ok = sum("supported" in x["verdicts"] for x in res); sup = sum(v == "supported" for x in res for v in x["verdicts"]); tot = sum(len(x["verdicts"]) for x in res)
print(f"G1: sentences {len(res)} with >=1 supported alt {ok} ({ok / max(1, len(res)):.0%}) | alt verdicts supported {sup}/{tot} "
      f"({sup / max(1, tot):.0%}) | this run only; whole file: distill/v5_op5_pairs.py")
