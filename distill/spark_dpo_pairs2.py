"""2026-11-10 On-policy DPO pairs, round 5 (fixes the dpo3 runaway: 36/42 dev outputs ran to the 3000-token cap, repeats, anchor spam).
Differences from spark_dpo_pairs.py:
- a sample is DEGENERATE if it hit the token cap, has a sentence with >= 3 anchors, > 10 % duplicate sentences, or a > 400-char
  piece without 。(newline list). Degenerate samples can only be the rejected; their duplicate/spam pieces are in the rejected loss.
- the chosen is always a complete sample (model stopped by itself): rows carry c_eos=1 so dpo_masked.py --eos-w trains the stop.
- score = unique supported - 3*contradicted - unsupported + W*cov; cov counts one anchor per supported sentence and is
  0.5*(share of 5-min windows cited) + 0.5*(worst of the 4 meeting quarters), so the second half of long meetings counts.
- contradiction is a constraint: chosen contradicted share <= rejected (waived when the rejected is degenerate).
--rd (readability format, user 2026-11-10: readability > length): PROMPT_PROSE_RD with the duration-based length; the judged
dirs are the flattened ones (--suffix, eval/flatten_sections.py) and the training text is prose_sectioned. A sample is also
degenerate without >= 2 topic headers + 「## 決定」 + 「## 待辦」, or longer than 1.5x the target. Headers are in the chosen loss.
Usage: spark_dpo_pairs2.py OUT.jsonl --k 8 --prefix dpo3s TAG:TRANSCRIPTS ..."""
import argparse, json, os, re, statistics
from collections import Counter

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("specs", nargs="+")
ap.add_argument("--k", type=int, default=8); ap.add_argument("--prefix", default="dpo3s"); ap.add_argument("--gap", type=float, default=3)
ap.add_argument("--max-unparsed", type=float, default=0.1); ap.add_argument("--len-range", default="1500 至 2000")
ap.add_argument("--cov-bonus", type=float, default=60); ap.add_argument("--cap-tokens", type=int, default=2990)
ap.add_argument("--max-chosen-chars", type=int, default=0, help="chosen longer than this are not eligible (0 = no limit)")
ap.add_argument("--rd", action="store_true"); ap.add_argument("--suffix", default="", help="suffix of the judged sample dirs and reports, e.g. -flat")
a = ap.parse_args()
CTS = re.compile(r"^\[(\d+(?::\d+)+)\]", re.M); CAN = re.compile(r"\[(\d+(?::\d+)+)\]")
csec = lambda t: sum(int(x) * 60 ** i for i, x in enumerate(reversed(t.split(":"))))
key = lambda s: s.replace("\n", "").strip()
body = lambda s: CAN.sub("", key(s))
split = lambda prose: re.split(r"(?<=[。！？])", prose)


def cov(rs, ts):
    """One anchor (the first) per supported sentence. Returns 0.5*global window share + 0.5*worst quarter (>= 20 min)."""
    t0, t1 = min(ts), max(ts); n = (t1 - t0) // 300 + 1
    hit = set()
    for r in rs:
        m = CAN.search(r["sentence"])
        if r["verdict"] == "supported" and m and 0 <= (csec(m.group(1)) - t0) // 300 < n:
            hit.add((csec(m.group(1)) - t0) // 300)
    g = len(hit) / n
    if n < 4:
        return g
    q = [len({h for h in hit if h * 4 // n == k}) / max(1, len([w for w in range(n) if w * 4 // n == k])) for k in range(4)]
    return 0.5 * g + 0.5 * min(q)


src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../eval/onepass_summary.py"), encoding="utf-8").read()
PROMPT = re.search(r'PROMPT_PROSE_500F = """(.*?)"""', src, re.S).group(1).replace("350 至 450", a.len_range)
PROMPT_RD = re.search(r'PROMPT_PROSE_RD = """(.*?)"""', src, re.S).group(1)


def rd_target(ts):   # same rule as onepass_summary.rd_len
    return min(2200, 400 + round(6 * (max(ts) - min(ts)) / 3600) * 100)


def fkey(p):
    """Key of a piece of sectioned text in the flattened verdicts (flatten_sections.py: bullet dropped, 。 added after a final anchor)."""
    t = re.sub(r"^[-*]\s*", "", key(p))
    return t + "。" if re.search(r"\]$", t) else t


def rd_split(prose):
    """Pieces that concatenate back to the sectioned prose: whole header / '- 無' lines, sentences elsewhere."""
    res = []
    for l in prose.splitlines(keepends=True):
        if l.strip().startswith("#") or re.fullmatch(r"[-*]\s*無[。.]?", l.strip()) or not l.strip():
            res.append(l)
        else:
            res += [x for x in split(l) if x]
    return res


def is_fmt(p):
    return p.strip().startswith("#") or bool(re.fullmatch(r"[-*]\s*無[。.]?", p.strip()))
st = Counter(); out = open(a.out, "w", encoding="utf-8"); clen = []; rlen = []


def flags(prose, verdict, bad):
    """Pieces concatenate back to the prose. chosen: supported pieces; rejected: contradicted/unsupported, repeats, anchor spam."""
    res = []; seen = set()
    for p in (rd_split(prose) if a.rd else split(prose)):
        v = verdict.get(fkey(p) if a.rd else key(p)); b = body(p)
        if a.rd and (is_fmt(p) or not p.strip()):
            res.append([p, int(not bad and bool(p.strip()))]); continue
        if bad:
            f = v in ("contradicted", "unsupported") or (len(b) > 4 and b in seen) or len(CAN.findall(p)) >= 3
        else:
            f = v == "supported"
        seen.add(b); res.append([p, int(f)])
    return res


for spec in a.specs:
    tag, tr = spec.split(":")
    rows = {}
    for k in range(a.k):
        f = f"reports/spark/{a.prefix}-{tag}-s{k}{a.suffix}.json"
        if os.path.exists(f):
            for r in json.load(open(f))["rows"]:
                rows.setdefault((r["id"], k), []).append(r)
    for sid in json.load(open(f"data/split_rft_{tag}.json"))["heldout"]:
        TX = open(f"{tr}/{sid}.txt", encoding="utf-8").read(); ts = [csec(t) for t in CTS.findall(TX)]
        cands = []
        for k in range(a.k):
            rs = rows.get((sid, k)); p = f"runs/student/{a.prefix}-{tag}-s{k}{a.suffix}/{sid}.json"; raw = f"runs/student/{a.prefix}-{tag}-s{k}raw/{sid}.json"
            if not rs or not os.path.exists(p) or not ts:
                continue
            v = Counter(r["verdict"] for r in rs)
            if v["unparsed"] / len(rs) > a.max_unparsed:
                st["unjudged_sample"] += 1; continue
            d = json.load(open(p, encoding="utf-8")); prose = d.get("prose_sectioned", d["prose"]) if a.rd else d["prose"]
            pieces = [x for x in (rd_split(prose) if a.rd else split(prose)) if key(x) and not (a.rd and is_fmt(x))] or [""]; bodies = [body(x) for x in pieces]
            capped = os.path.exists(raw) and (json.load(open(raw)).get("usage") or {}).get("completion_tokens", 0) >= a.cap_tokens
            deg = (capped or any(len(CAN.findall(x)) >= 3 for x in pieces) or 1 - len(set(bodies)) / len(bodies) > 0.1
                   or any(len(x) > 400 for x in pieces) or (a.max_chosen_chars and len(prose) > a.max_chosen_chars))
            if a.rd:
                heads = [l.strip() for l in prose.splitlines() if l.strip().startswith("## ")]
                deg = deg or len(heads) < 4 or "## 決定" not in heads or "## 待辦" not in heads or len(prose) > 1.5 * (rd_target(ts) + 100)
            usup = len({body(r["sentence"]) for r in rs if r["verdict"] == "supported"})
            cv = cov(rs, ts); score = usup - 3 * v["contradicted"] - v["unsupported"] + a.cov_bonus * cv
            cands.append(dict(score=score, contr=v["contradicted"] / len(rs), verdict={r["sentence"]: r["verdict"] for r in rs},
                              prose=prose, cov=cv, deg=bool(deg)))
            st["samples"] += 1; st["degenerate"] += bool(deg)
        clean = [c for c in cands if not c["deg"]]
        if len(cands) < 2 or not clean:
            st["no_clean_or_lt2"] += 1; continue
        hi = max(clean, key=lambda c: c["score"])
        degs = [c for c in cands if c["deg"]]
        lo = min(degs, key=lambda c: c["score"]) if degs else min(cands, key=lambda c: c["score"])
        if lo is hi:
            st["single"] += 1; continue
        if not lo["deg"] and (hi["score"] - lo["score"] < a.gap or hi["contr"] >= lo["contr"] or hi["cov"] < lo["cov"]):
            st["small_gap_or_constraint"] += 1; continue
        if lo["deg"] and hi["contr"] > lo["contr"] + 0.05:
            st["deg_rejected_but_chosen_worse"] += 1; continue
        cp, rp = flags(hi["prose"], hi["verdict"], False), flags(lo["prose"], lo["verdict"], True)
        if not any(f for _, f in cp) or not any(f for _, f in rp):
            st["no_loss_span"] += 1; continue
        out.write(json.dumps({"session": sid, "domain": tag, "prompt": [{"role": "user", "content": PROMPT_RD.format(tx=TX, len=f"{rd_target(ts) - 100} 至 {rd_target(ts) + 100}") if a.rd else PROMPT.format(tx=TX)}],
                              "c_parts": cp, "r_parts": rp, "c_eos": 1, "gap": hi["score"] - lo["score"], "r_deg": lo["deg"]}, ensure_ascii=False) + "\n")
        st[f"pairs_{tag}"] += 1; st["rejected_degenerate"] += lo["deg"]; clen.append(len(hi["prose"])); rlen.append(len(lo["prose"]))
print(dict(st))
if clen:
    print("chosen chars median", int(statistics.median(clen)), "rejected", int(statistics.median(rlen)),
          "chosen longer", round(sum(c > r for c, r in zip(clen, rlen)) / len(clen), 2))
