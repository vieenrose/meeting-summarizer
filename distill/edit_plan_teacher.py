"""Edit-plan teacher (2026-10-29): Haiku writes eval/edit_plan.PROMPT plans for the same training chunks as
distill/compress_teacher.py; code applies each plan, the retention judge scores the result, and a plan is kept when nothing
is distorted, <= 15 % of items are lost and the list got >= 15 % shorter. Rows train the student to emit plans.
Output: jsonl {"id", "keep", "messages", "n_in", "chars_in", "chars_out", "verdicts", "ratio"}."""
import argparse, json, os, random, re, sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eval"))
from haiku_chat import client  # noqa: E402
from edit_plan import PROMPT, apply, numbered  # noqa: E402
from judge_retention import PROMPT as RPROMPT, V  # noqa: E402
import compress_teacher as ct  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratios", default="0.5,0.65", help="char targets stated in the prompt, sampled per chunk")
    ap.add_argument("--n", type=int, default=0, help="first n chunks only (smoke test)")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ev, seen, jobs = ct.eval_ids(), set(), []
    import glob
    for pat in ct.SRC:
        for f in sorted(glob.glob(f"runs/student/{pat}/*.json")):
            sid = os.path.basename(f)[:-5]
            assert sid not in ev, f"eval session in training inputs: {f}"
            it = ct.items(json.load(open(f)).get("prose", ""))
            if len(it) < 8 or "\n".join(it) in seen:
                continue
            seen.add("\n".join(it))
            for j, c in enumerate(ct.chunks(it, 1600)):
                if len(c) >= 6:
                    jobs.append((f"{f.split('/')[-2]}/{sid}#{j}", c))
    random.seed(0); random.shuffle(jobs)
    done = {json.loads(l)["id"] for l in open(a.out)} if os.path.exists(a.out) else set()
    jobs = [j for j in jobs if j[0] not in done][:a.n or None]
    ratios = [float(x) for x in a.ratios.split(",")]
    print(f"{len(jobs)} chunks to do", flush=True)
    teacher, judge = client("haiku", "h", 3000), client("haiku", "h", 3000)

    def one(job):
        jid, c = job
        ratio = random.Random(jid).choice(ratios)
        user = PROMPT.format(c=round(sum(map(len, c)) * ratio, -1), n=len(c), items=numbered(c))
        plan = "\n".join(l.strip() for l in teacher([{"role": "user", "content": user}]).strip().splitlines() if l.strip())
        got = apply(c, plan)
        if not got:
            return None
        for _ in range(3):
            m = re.search(r"\{.*\}", judge([{"role": "user", "content": RPROMPT.format(
                n=len(c), short="\n".join(got), orig=numbered(c))}]), re.S)
            try:
                d = json.loads(m.group(0)); vs = [(d.get(str(i + 1)) or {}).get("v") for i in range(len(c))]
                if all(v in V for v in vs):
                    break
            except (AttributeError, ValueError):
                pass
        else:
            return None
        ci, co = sum(map(len, c)), sum(map(len, got))
        keep = vs.count("distorted") == 0 and vs.count("lost") <= 0.15 * len(c) and co <= 0.85 * ci
        return {"id": jid, "keep": keep, "ratio": ratio, "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": plan}],
                "n_in": len(c), "n_out": len(got), "chars_in": ci, "chars_out": co, "verdicts": vs}

    with ThreadPoolExecutor(a.parallel) as ex, open(a.out, "a") as fo:
        for i, r in enumerate(ex.map(one, jobs)):
            if r:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n"); fo.flush()
            if i % 50 == 0:
                print(i, flush=True)


if __name__ == "__main__":
    main()
