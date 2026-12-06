"""On-policy DPO pairs for the compression pass (2026-10-28, round 1 of the approved RL plan). For training-side 重點清單
chunks (runs/student/ctrain-*; eval sessions refused), sample --k replies from the deployed student (LiteRT mfa_server,
temperature 1.0, the exact phone prompt), judge each with the Haiku retention judge and rank by
distill/compress_teacher.score (retention - 0.5 x length ratio) under compress_teacher.gate (anchors valid, no distortion,
<= 10 % lost, >= 20 % shorter). chosen = best gated sample (else the gated Haiku teacher reply for that chunk, if any);
rejected = worst-scoring sample. Pairs with a score gap < --min-gap are dropped.
Output rows: {"session", "prompt": [user], "chosen", "rejected", "weight", "scores"} for sft_mobile_qat.py --dpo."""
import argparse, glob, json, os, random, re, sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eval"))
from compress_teacher import SRC, anchors_ok, eval_ids, gate, score  # noqa: E402
import compress_pass as cp  # noqa: E402
from compress_pass import PROMPT_GROUPED, call, chunks, items  # noqa: E402
from judge_retention import PROMPT as RPROMPT, V  # noqa: E402
from haiku_chat import client  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="student mfa_server /v1")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--n-chunks", type=int, default=160)
    ap.add_argument("--offset", type=int, default=0, help="skip the first N shuffled chunks (used by an earlier round)")
    ap.add_argument("--ratio", type=float, default=0.75)
    ap.add_argument("--chunk-chars", type=int, default=1600)
    ap.add_argument("--min-gap", type=float, default=0.05)
    ap.add_argument("--teacher", default="data/train/compress_teacher.jsonl")
    ap.add_argument("--parallel", type=int, default=2, help="student calls in flight (mfa_server workers)")
    ap.add_argument("--samples", required=True, help="jsonl cache of judged samples (resumable)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cp.STYLE, cp.TEMP = "grouped", 1.0   # the phone prompt, sampled
    ev, jobs = eval_ids(), []
    for pat in SRC:
        for f in sorted(glob.glob(f"runs/student/{pat}/*.json")):
            sid = os.path.basename(f)[:-5]
            assert sid not in ev, f"eval session in training inputs: {f}"
            it = items(json.load(open(f)).get("prose", ""))
            if len(it) >= 8:
                jobs += [(f"{f.split('/')[-2]}/{sid}#{j}", c) for j, c in enumerate(chunks(it, a.chunk_chars)) if len(c) >= 6]
    random.seed(1); random.shuffle(jobs); jobs = jobs[a.offset:a.offset + a.n_chunks]
    teach = {}
    if os.path.exists(a.teacher):
        for l in open(a.teacher):
            r = json.loads(l)
            if r["keep"]:
                teach[r["id"]] = r
    done = {}
    if os.path.exists(a.samples):
        for l in open(a.samples):
            r = json.loads(l); done.setdefault(r["id"], []).append(r)
    judge = client("haiku", "haiku")
    fo = open(a.samples, "a")

    def judge_one(jid, c, out, j):
        got = items(out)
        r = {"id": jid, "j": j, "reply": out, "n_in": len(c), "n_out": len(got), "chars_in": sum(map(len, c)),
             "chars_out": sum(map(len, got)), "anchors_ok": anchors_ok(c, got), "verdicts": None}
        if got:
            for _ in range(3):
                m = re.search(r"\{.*\}", judge([{"role": "user", "content": RPROMPT.format(
                    n=len(c), short="\n".join(got), orig="\n".join(f"{i+1}. {s}" for i, s in enumerate(c)))}]), re.S)
                try:
                    d = json.loads(m.group(0)); vs = [(d.get(str(i + 1)) or {}).get("v") for i in range(len(c))]
                    if all(v in V for v in vs):
                        r["verdicts"] = vs; break
                except (AttributeError, ValueError):
                    pass
        if r["verdicts"] is None:   # empty or unjudgeable reply: everything lost
            r["verdicts"] = ["lost"] * len(c)
        r["keep"], r["score"] = gate(r), round(score(r), 3)
        return r

    def one(job):
        jid, c = job
        have = done.get(jid, [])
        k = max(1, round(len(c) * a.ratio))
        for j in range(len(have), a.k):
            out, u = call(a.url, "x", c, k, 2200)
            if u.get("finish") == "length":
                out = ""   # truncated reply never ends up as chosen
            r = judge_one(jid, c, out, j)
            fo.write(json.dumps(r, ensure_ascii=False) + "\n"); fo.flush(); have.append(r)
        return jid, c, k, have

    pairs = []
    with ThreadPoolExecutor(a.parallel) as ex:
        for n, (jid, c, k, rs) in enumerate(ex.map(one, jobs)):
            ok = [r for r in rs if r["keep"]]
            best = max(ok, key=lambda r: r["score"]) if ok else teach.get(jid)
            worst = min(rs, key=lambda r: r["score"])
            if best is None:
                continue
            bs = best.get("score", score(best))
            if bs - worst["score"] < a.min_gap:
                continue
            chosen = best["reply"] if "reply" in best else best["messages"][1]["content"]
            user = PROMPT_GROUPED.format(k=k, n=len(c), items="\n".join(c))
            pairs.append({"session": jid.split("/")[1].split("#")[0], "prompt": [{"role": "user", "content": user}],
                          "chosen": chosen, "rejected": worst["reply"], "weight": 1.0,
                          "scores": [bs, worst["score"]], "chosen_src": "student" if ok else "teacher"})
            if n % 20 == 0:
                print(n, len(pairs), flush=True)
    with open(a.out, "w") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    st = [p["chosen_src"] for p in pairs]
    print(f"{len(pairs)} pairs from {len(jobs)} chunks (chosen: {st.count('student')} student, {st.count('teacher')} teacher)")


if __name__ == "__main__":
    main()
