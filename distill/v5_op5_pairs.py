"""2026-11-16 round 5 (docs/v5-round5-plan.md §3.4, §4 G1): sentence-level DPO rows from v5_op5_alts.py output.
rejected = a unit of the policy judged contradicted (or unsupported, kind `invented`); chosen = supported alternative(s) closest in
edit distance (minimal pair: same fact, corrected detail).
Filters (revised after the two plan reviews, 2026-11-16):
  wide      rejected re-judged "supported" with the wide excerpt AND its `why` quotes a timestamp outside the cited window (field
            `wide_far`) -> dropped: citation at the wrong place, not an error. "supported" on the SAME passage = leniency of the wide
            judge (4 of 9 such flips read by the 2nd review were real binding errors): kept, the Haiku filter arbitrates.
            An unsupported unit (v0) needs wide in {contradicted, unsupported} to become an `invented` pair, and their share is capped
  length    chosen within [lo, hi] x rejected; relative edit distance in (0, --max-red] (0.5: MINIMAL pair, the default 1.0 filtered
            nothing); at most --per-prefix chosen per rejected
  number    a chosen WITHOUT a number when the rejected has one is refused (dropping the number is the free way to be "supported")
  citation  chosen cites within --max-dt seconds of the rejected (same fact corrected, not another fact); no citation -> refused
  dedup     the same rejected text of the same meeting part is kept ONCE over the seeds (closest pair first), near-duplicates
            (relative edit distance <= --near) included: no repeated rows
  cap       at most --per-meeting pairs per MEETING over all seeds and parts (closest pairs first)
kind: item (line of ## 決定 / ## 待辦), first (first sentence of a topic), sent (other sentence), invented. --kinds selects.
Prints gate G1 (share of contradicted units with >= 1 supported alternative) and the pair statistics; exit 2 under --min-pairs.
Usage: v5_op5_pairs.py IN.jsonl [IN2.jsonl ...] --out OUT.jsonl [--per-prefix 2] [--per-meeting 40] [--lo 0.7] [--hi 1.3] [--max-red 0.5] [--max-dt 30] [--near 0.2]
                       [--kinds sent,first,item,invented] [--max-invented 0.15] [--min-pairs 800] [--keep-unconfirmed]
"""
import argparse, collections, json, re, sys
ap = argparse.ArgumentParser(); ap.add_argument("inp", nargs="+"); ap.add_argument("--out", required=True)
ap.add_argument("--per-prefix", type=int, default=2); ap.add_argument("--per-meeting", type=int, default=40)
ap.add_argument("--lo", type=float, default=0.7); ap.add_argument("--hi", type=float, default=1.3); ap.add_argument("--max-red", type=float, default=0.5)
ap.add_argument("--max-dt", type=float, default=30); ap.add_argument("--near", type=float, default=0.2)
ap.add_argument("--kinds", default="sent,first,invented")   # 2026-11-16 user: no lists in the format -> no `item` pairs; ap.add_argument("--max-invented", type=float, default=0.15)
ap.add_argument("--min-pairs", type=int, default=800); ap.add_argument("--keep-unconfirmed", action="store_true", help="keep contradicted units without a `wide` verdict")
a = ap.parse_args()
KINDS = set(a.kinds.split(","))
CITE = re.compile(r"\s*\[[\d:,\s]+\]")
body = lambda s: CITE.sub("", s).strip().rstrip("。")
NUM = re.compile(r"\d|[一二三四五六七八九十百千萬億兩]{2,}|[一二三四五六七八九十兩半][成倍趴%％]")   # = eval/dp_boot.py
CIT1 = re.compile(r"\[(\d{1,2}(?::\d{2}){1,2})\]"); sec = lambda t: sum(int(x) * 60 ** i for i, x in enumerate(reversed(t.split(":"))))


def ed(x, y):
    d = list(range(len(y) + 1))
    for i, p_ in enumerate(x, 1):
        p, d[0] = d[0], i
        for j, q in enumerate(y, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (p_ != q))
    return d[-1]


def kind(r):
    if r.get("v0", "contradicted") == "unsupported":
        return "invented"
    heads = re.findall(r"(?m)^## *(.*)$", r["prefix"])
    if heads and re.fullmatch(r"(決定|待辦)(事項)?[:：]?", heads[-1].strip()):   # the list sections only, not a topic title starting with 決定
        return "item"
    return "first" if re.search(r"(^|\n)## [^\n]*\n\s*$", r["prefix"]) else "sent"


rows, seen = [], set()
for p in a.inp:
    for l in open(p, encoding="utf-8"):
        r = json.loads(l); k = (r["dom"], r["session"], r.get("seed"), r.get("pos"))
        if k not in seen:
            seen.add(k); rows.append(r)
for r in rows: r["kind"] = kind(r)
allrows = rows; rows = [r for r in allrows if r["kind"] != "invented"]   # G1 is defined on the contradicted units
g1rows = [r for r in rows if not r.get("pf")]   # G1 on the units whose 8 alternatives were ALL judged (no --prefilter)
n = len(g1rows); g1 = sum("supported" in r["verdicts"] for r in g1rows)
V = collections.Counter(v for r in g1rows for v in r["verdicts"])
print(f"units {len(allrows)} | kind {dict(collections.Counter(r['kind'] for r in allrows))} | wide verdict of the rejected {dict(collections.Counter(str(r.get('wide')) for r in allrows))}")
print(f"G1 sentences {n} | >=1 supported alt {g1} ({g1 / max(1, n):.1%}) gate>=50% {'PASS' if g1 >= 0.5 * n else 'FAIL'} | alt verdicts {dict(V)}")
for dom in sorted({r["dom"] for r in g1rows}):
    x = [r for r in g1rows if r["dom"] == dom]; print(f"  {dom}: {len(x)} sentences, {sum('supported' in r['verdicts'] for r in x) / len(x):.0%} with a supported alt")

cand, drop, lenient = [], collections.Counter(), []
for r in allrows:
    rej = r["rejected"].strip(); rb = body(rej); c = []
    if r["kind"] not in KINDS: drop["kind not selected"] += 1; continue
    w = r.get("wide")
    if w == "supported" and r.get("wide_far", True): drop["rejected supported elsewhere in the part (window artefact)"] += 1; continue
    if w == "supported": lenient.append(r); w = "contradicted"   # same passage, lenient wide judge: stays a candidate
    if w not in ("contradicted", "unsupported") and (r["kind"] == "invented" or not a.keep_unconfirmed): drop["rejected not confirmed (no wide verdict)"] += 1; continue
    tr = CIT1.findall(rej)
    for x, v in zip(r["alts"], r["verdicts"]):
        if v != "supported":
            continue
        xb = body(x)
        if xb == rb: drop["same text"] += 1; continue
        if not a.lo <= len(xb) / max(1, len(rb)) <= a.hi: drop["length"] += 1; continue
        if NUM.search(rb) and not NUM.search(xb): drop["chosen loses the number"] += 1; continue
        tx = CIT1.findall(x)
        if tr and (not tx or abs(sec(tx[0]) - sec(tr[0])) > a.max_dt): drop["chosen cites elsewhere or nothing"] += 1; continue
        red = ed(xb, rb) / max(len(xb), len(rb))
        if red > a.max_red: drop["edit distance"] += 1; continue
        c.append((red, x))
    c.sort()
    for red, x in c[:a.per_prefix]:
        cand.append((red, r, x))
    drop["over per-prefix"] += max(0, len(c) - a.per_prefix)
cand.sort(key=lambda t: t[0]); cnt = collections.Counter(); out = []; owner = {}; chosen_seen = set(); kept_rej = collections.defaultdict(list)
for red, r, x in cand:   # closest pairs first: inter-seed dedup, then the per-meeting cap
    part = (r["dom"], r["session"]); rk = part + (body(r["rejected"].strip()),); me = (r.get("seed"), r.get("pos"))
    if owner.setdefault(rk, me) != me: drop["same rejected text in another seed"] += 1; continue
    if any(m != me and ed(rk[2], b) / max(len(rk[2]), len(b), 1) <= a.near for b, m in kept_rej[part]): drop["near-duplicate rejected in another seed"] += 1; continue
    if part + (body(x),) in chosen_seen: drop["same chosen text in the part"] += 1; continue
    k = (r["dom"], r["session"].split("__p")[0])
    if cnt[k] >= a.per_meeting: drop["over per-meeting"] += 1; continue
    cnt[k] += 1; chosen_seen.add(part + (body(x),)); kept_rej[part].append((rk[2], me))
    out.append(dict(session=r["session"], dom=r["dom"], seed=r.get("seed"), prompt=r["prompt"], prefix=r["prefix"], chosen=x, rejected=r["rejected"].strip(),
                    red=round(red, 3), kind=r["kind"], wide=r.get("wide"), weight=1.0))
inv = [o for o in out if o["kind"] == "invented"]; lim = int(a.max_invented * (len(out) - len(inv)) / max(1e-9, 1 - a.max_invented))
if len(inv) > lim:   # invented pairs capped at --max-invented of the file (closest first)
    cut = {id(o) for o in sorted(inv, key=lambda o: o["red"])[lim:]}; drop["invented over the share cap"] += len(cut); out = [o for o in out if id(o) not in cut]
out.sort(key=lambda o: (o["dom"], o["session"], o["seed"] or 0, len(o["prefix"])))
with open(a.out, "w", encoding="utf-8") as f:
    for o in out:
        f.write(json.dumps(o, ensure_ascii=False) + "\n")
reds = sorted(o["red"] for o in out); q = lambda z: reds[int(z * (len(reds) - 1))] if reds else 0
ny = len({(o["dom"], o["session"], o["seed"], len(o["prefix"])) for o in out if o["kind"] != "invented"}); n = len(rows)
print(f"yield: {ny} of {n} contradicted units give >= 1 pair after the filters ({ny / max(1, n):.1%}) | rejected kept although the wide judge said supported on the same passage: {len(lenient)}")
print(f"pairs {len(out)} from {len({(o['session'], o['seed'], len(o['prefix'])) for o in out})} sentences, {len({o['session'].split('__p')[0] for o in out})} meetings | "
      f"by dom {dict(collections.Counter(o['dom'] for o in out))} | by kind {dict(collections.Counter(o['kind'] for o in out))} | pairs per meeting max {max(cnt.values(), default=0)} | relative edit distance q25/50/75 {q(.25):.2f}/{q(.5):.2f}/{q(.75):.2f} | dropped {dict(drop)}")
if len(out) < a.min_pairs:
    print(f"STOP: {len(out)} pairs < {a.min_pairs} (plan §8: no training under the minimum)"); sys.exit(2)
