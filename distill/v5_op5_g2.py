"""2026-11-16 round 5 gates G2 / G2b (docs/v5-round5-plan.md §4): label precision of the DPO pairs, by a judge of another family.
N pairs drawn at random (seeded) from the rows of v5_op5_pairs.py; `rejected` and `chosen` are each re-judged by Claude Haiku
(low effort, CLI) with the SAME excerpt and the SAME prompt as the q38 judge (eval/judge_prose_tx.py).
G2: rejected confirmed "contradicted or unsupported" >= 80 %, chosen confirmed "supported" >= 85 %, and BOTH on the same pair >= 70 %
(the two marginal rates can pass while a third of the pairs has one wrong side).
The rejected side of an `invented` pair is judged with the WIDE excerpt (eval/wide_excerpt.py).
--n 0 judges every pair and --filter OUT.jsonl writes the rows on which both judges agree (rejected not supported AND chosen
supported): the agreement filter of the revised plan (2605.26840: preference pairs filtered by the agreement of imperfect metrics).
Writes OUT.jsonl (resumable) and OUT.review.md: the first --review pairs + every disagreement among them, with the excerpt, to be
read by hand (G2b: repair = same fact with the detail corrected, avoidance = other fact or vaguer sentence).
Usage: v5_op5_g2.py ROWS.jsonl --out reports/v5_r5_g2.jsonl [--n 200 | --n 0 --filter ROWS_agree.jsonl] [--review 30] [--seed 5] [--n-k 32] [--par 6]
"""
import argparse, collections, json, os, random, re, sys
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "eval")); sys.path.insert(0, HERE)
import judge_prose_tx as J  # noqa: E402
import wide_excerpt as W  # noqa: E402
from haiku_list_targets import haiku  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("rows"); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=200)
ap.add_argument("--review", type=int, default=30); ap.add_argument("--seed", type=int, default=5); ap.add_argument("--n-k", type=int, default=32)
ap.add_argument("--par", type=int, default=6); ap.add_argument("--filter", help="write the rows confirmed by Haiku on both sides")
ap.add_argument("--max-invented", type=float, default=0.15, help="share of `invented` rows AFTER the agreement filter (v5_op5_pairs.py caps it before)"); a = ap.parse_args()
CWD = os.path.expanduser("~/.cache/ms-tools/haiku_cwd"); SYS = "You are a careful fact-checking judge. Follow the instructions of the user and answer with the requested JSON only."
rows = [json.loads(l) for l in open(a.rows, encoding="utf-8")]
random.Random(a.seed).shuffle(rows); rows = rows[:a.n] if a.n else rows
key = lambda r: f"{r['dom']}|{r['session']}|{r.get('seed')}|{len(r['prefix'])}|{r['chosen'][:20]}"
done = {}
if os.path.exists(a.out):
    for l in open(a.out, encoding="utf-8"):
        d = json.loads(l); done[d["key"]] = d

TX = {}
def excerpt(r, sent):
    k = (r["dom"], r["session"])
    if k not in TX:
        TX[k] = [J.parse_line(x) for x in open(f"data/v5/n{a.n_k}k/{r['dom']}/transcripts/{r['session']}.txt", encoding="utf-8").read().splitlines() if x.strip()]
    if r.get("kind") == "invented" and sent == r["rejected"]:
        return W.wide(sent, TX[k], 2)   # "invented" = not in the part at all: the narrow window cannot confirm it (it only repeats "unsupported")
    return J.excerpt(sent, TX[k]) or J.retrieve(sent, TX[k])


def verdict(ex, sent):
    for _ in range(2):
        rep, cost = haiku(CWD, J.PROMPT.format(excerpt=ex, sentence=sent), system=SYS)
        f = re.findall(r"\{[^{}]*\"verdict\"[^{}]*\}", rep)
        try:
            return json.loads(f[-1])["verdict"], cost
        except Exception:
            pass
    return "unparsed", 0


def one(r):
    exr, exc = excerpt(r, r["rejected"]), excerpt(r, r["chosen"])
    (vr, c1), (vc, c2) = verdict(exr, r["rejected"]), verdict(exc, r["chosen"])
    return dict(key=key(r), dom=r["dom"], session=r["session"], rejected=r["rejected"], chosen=r["chosen"], red=r.get("red"), haiku_rejected=vr, haiku_chosen=vc,
                excerpt_rejected=exr, excerpt_chosen=exc, cost=c1 + c2)


todo = [r for r in rows if key(r) not in done]
print(f"pairs {len(rows)} (already judged {len(rows) - len(todo)})", flush=True)
with open(a.out, "a", encoding="utf-8") as f, ThreadPoolExecutor(a.par) as ex:
    for d in ex.map(one, todo):
        done[d["key"]] = d; f.write(json.dumps(d, ensure_ascii=False) + "\n"); f.flush()
res = [done[key(r)] for r in rows if key(r) in done]
ok = [d for d in res if "unparsed" not in (d["haiku_rejected"], d["haiku_chosen"])]
agree = lambda d: d["haiku_rejected"] in ("contradicted", "unsupported") and d["haiku_chosen"] == "supported"
rj = sum(d["haiku_rejected"] in ("contradicted", "unsupported") for d in ok); ch = sum(d["haiku_chosen"] == "supported" for d in ok); n = max(1, len(ok)); jt = sum(map(agree, ok))
print(f"G2 judged {len(ok)}/{len(res)} | rejected confirmed (contradicted or unsupported) {rj / n:.1%} gate>=80% {'PASS' if rj >= .8 * n else 'FAIL'} "
      f"(contradicted alone {sum(d['haiku_rejected'] == 'contradicted' for d in ok) / n:.1%}) | chosen confirmed supported {ch / n:.1%} gate>=85% {'PASS' if ch >= .85 * n else 'FAIL'} "
      f"| both on the same pair {jt / n:.1%} gate>=70% {'PASS' if jt >= .7 * n else 'FAIL'} | chosen verdicts {dict(collections.Counter(d['haiku_chosen'] for d in ok))} | cost ${sum(d['cost'] for d in res):.2f}")
for dom in sorted({d["dom"] for d in ok}):
    x = [d for d in ok if d["dom"] == dom]
    print(f"  {dom}: n={len(x)} rejected confirmed {sum(d['haiku_rejected'] in ('contradicted', 'unsupported') for d in x) / len(x):.0%} chosen confirmed {sum(d['haiku_chosen'] == 'supported' for d in x) / len(x):.0%} both {sum(map(agree, x)) / len(x):.0%}")
if a.filter:
    keep = [r for r in rows if key(r) in done and agree(done[key(r)])]
    inv = [r for r in keep if r.get("kind") == "invented"]; oth = len(keep) - len(inv); cap = int(a.max_invented * oth / (1 - a.max_invented))
    if len(inv) > cap:   # the filter removes more repair pairs than invented ones: re-apply the cap, closest pairs first
        gone = {id(r) for r in sorted(inv, key=lambda r: r.get("red") or 0)[cap:]}; keep = [r for r in keep if id(r) not in gone]
        print(f"invented rows capped after the filter: {len(inv)} -> {cap}")
    keep.sort(key=lambda o: (o["dom"], o["session"], o.get("seed") or 0, len(o["prefix"])))
    with open(a.filter, "w", encoding="utf-8") as f:
        for r in keep: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"agreement filter: kept {len(keep)}/{len(rows)} rows -> {a.filter} | by dom {dict(collections.Counter(r['dom'] for r in keep))} | by kind {dict(collections.Counter(r.get('kind') for r in keep))}")
with open(re.sub(r"\.jsonl$", "", a.out) + ".review.md", "w", encoding="utf-8") as f:
    f.write("# G2 / G2b review: q38 says rejected = contradicted, chosen = supported\n\n")
    for i, d in enumerate(res[:a.review]):
        dis = d["haiku_rejected"] == "supported" or d["haiku_chosen"] != "supported"
        f.write(f"## {i + 1}. {d['dom']} {d['session']} red={d['red']}{'  **DISAGREEMENT**' if dis else ''}\n\n- rejected (Haiku: {d['haiku_rejected']}): {d['rejected']}\n"
                f"- chosen (Haiku: {d['haiku_chosen']}): {d['chosen']}\n\n```\n{d['excerpt_chosen']}\n```\n\n")
print("review file", re.sub(r"\.jsonl$", "", a.out) + ".review.md")
