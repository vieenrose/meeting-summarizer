"""Training data for the compression pass (2026-10-27, phase 1). E2B zero-shot copies its list (MS-dev 84->84 items) and
E2B is the model for phones too small for E4B, so it must learn the pass itself.

Inputs: the students' own 重點清單 on training-side sessions only (OPD rollouts + onpol-ft-ep0; none in h38, q12, ali20,
MS-dev, MoneyShow held-out — checked at load). Each list is cut into the same <=1600-char chunks the phone uses, the
teacher compresses each chunk with eval/compress_pass.PROMPT, and the retention judge (eval/judge_retention.PROMPT) keeps
a chunk only if no original item is lost or distorted, at most one is partial, and it got at least 15 % shorter.
Output: jsonl {"id", "messages": [user, assistant], "n_in", "n_out", "chars_in", "chars_out", "verdicts"}."""
import argparse, glob, json, os, random, re, sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eval"))
from haiku_chat import client  # noqa: E402
from compress_pass import PROMPT, PROMPT_GROUPED, chunks, items  # noqa: E402
from judge_retention import PROMPT as RPROMPT, V  # noqa: E402

SRC = ["ctrain-*"]   # E2B 重點清單 on training sessions (scripts/compress_train_lists*.sh)
EVAL = ["data/split_msdev.json", "data/split_rt_quick12.json", "data/split_ali20.json", "data/split_rt_heldout38.json"]


TS = re.compile(r"^\s*\[(\d+:\d{2}(?::\d{2})?)\]")


def anchors_ok(c, got):   # every output anchor must be an input anchor (merged items keep the earliest one)
    src = {TS.match(l).group(1) for l in c if TS.match(l)}
    return all(TS.match(l) and TS.match(l).group(1) in src for l in got)


def score(r):   # user 2026-10-27: some loss is allowed, balance it against length. retention - 0.5 x kept-length ratio
    v, n = r["verdicts"], r["n_in"]
    ret = (v.count("kept") + v.count("partial") / 2) / n
    return ret - 0.5 * r["chars_out"] / r["chars_in"]


LOST_MAX = float(os.environ.get("COMPRESS_LOST_MAX", "0.1"))
CHARS_MAX = float(os.environ.get("COMPRESS_CHARS_MAX", "0.8"))


def gate(r):   # no distortion ever, anchors valid, <= 10 % items lost, >= 20 % shorter
    v = r["verdicts"]
    return (r.get("anchors_ok", True) and v.count("distorted") == 0 and v.count("lost") <= LOST_MAX * r["n_in"]
            and r["chars_out"] <= CHARS_MAX * r["chars_in"])


def eval_ids():
    ev = set(json.load(open("data/split_moneyshow.json"))["heldout"])
    for s in EVAL:
        for v in json.load(open(s)).values():
            if isinstance(v, list):
                ev.update(v)
    return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-url", required=True)
    ap.add_argument("--teacher-model", required=True)
    ap.add_argument("--judge-url", required=True)
    ap.add_argument("--judge-model", required=True)
    ap.add_argument("--ratio", type=float, default=0.75)  # 0.5 forces dropping facts (c0 E4B lost 15 %)
    ap.add_argument("--chunk-chars", type=int, default=1600)
    ap.add_argument("--budget", type=float, default=0.6, help="teacher only: ask for <= budget x input chars (Haiku barely shortens otherwise)")
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--style", default="flat", choices=["flat", "grouped"])
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ev, seen, jobs = eval_ids(), set(), []
    for pat in SRC:
        for f in sorted(glob.glob(f"runs/student/{pat}/*.json")):
            sid = os.path.basename(f)[:-5]
            assert sid not in ev, f"eval session in training inputs: {f}"
            it = items(json.load(open(f)).get("prose", ""))
            if len(it) < 8 or "\n".join(it) in seen:
                continue
            seen.add("\n".join(it))
            for j, c in enumerate(chunks(it, a.chunk_chars)):
                if len(c) >= 6:
                    jobs.append((f"{f.split('/')[-2]}/{sid}#{j}", c))
    old = [json.loads(l) for l in open(a.out)] if os.path.exists(a.out) else []
    for r in old:   # re-gate rows written under an earlier rule
        r.setdefault("anchors_ok", anchors_ok(items(r["messages"][0]["content"].split("原清單")[-1]), items(r["messages"][1]["content"])))
        r["keep"], r["score"] = gate(r), round(score(r), 3)
    if old:
        with open(a.out, "w") as fo:
            fo.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in old)
    done = {r["id"] for r in old}
    jobs = [j for j in jobs if j[0] not in done]
    print(f"{len(seen)} lists, {len(jobs)} chunks to do", flush=True)
    teacher = client(a.teacher_url, a.teacher_model, 3000)
    judge = client(a.judge_url, a.judge_model, 3000)
    tmpl = PROMPT_GROUPED if a.style == "grouped" else PROMPT

    def one(job):   # up to --tries teacher samples; keep the first that passes the gate
        rs = [r for r in (one_try(job) for _ in range(a.tries)) if r]
        ok = [r for r in rs if r["keep"]]
        return max(ok, key=score) if ok else (rs[0] if rs else None)

    def one_try(job):
        jid, c = job
        k = max(1, round(len(c) * a.ratio))
        user = tmpl.format(k=k, n=len(c), items="\n".join(c))
        ask = user + f"\n\n（給你的額外要求：全部項目總字數控制在約 {int(sum(map(len, c)) * a.budget)} 字以內；靠合併與刪去贅字達成，數字、人名、公司、決議、待辦必須保留，次要或重複的細節可以省略；每則保留原清單的 [分:秒]。）"
        out = teacher([{"role": "user", "content": ask}]).strip()
        got = items(out)
        if not got:
            return None
        for _ in range(3):
            m = re.search(r"\{.*\}", judge([{"role": "user", "content": RPROMPT.format(
                n=len(c), short="\n".join(got), orig="\n".join(f"{i+1}. {s}" for i, s in enumerate(c)))}]), re.S)
            try:
                d = json.loads(m.group(0)); vs = [(d.get(str(i + 1)) or {}).get("v") for i in range(len(c))]
                if all(v in V for v in vs):
                    break
            except (AttributeError, ValueError):
                pass
        else:
            return None
        ci, co = sum(map(len, c)), sum(map(len, got))
        r = {"n_in": len(c), "chars_in": ci, "chars_out": co, "verdicts": vs, "anchors_ok": anchors_ok(c, got)}
        return {"id": jid, "keep": gate(r), "score": round(score(r), 3), "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": out}],
                "n_in": len(c), "n_out": len(got), "chars_in": ci, "chars_out": co, "verdicts": vs, "anchors_ok": r["anchors_ok"]}

    random.seed(0); random.shuffle(jobs)
    with ThreadPoolExecutor(a.parallel) as ex, open(a.out, "a") as fo:
        for i, r in enumerate(ex.map(one, jobs)):
            if r:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n"); fo.flush()
            if i % 50 == 0:
                print(i, flush=True)


if __name__ == "__main__":
    main()
