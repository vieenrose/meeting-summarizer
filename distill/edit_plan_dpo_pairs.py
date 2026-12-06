"""Edit-plan DPO pairs (2026-10-29): e2bP1 plans alone only reach 0.92-0.95x (mostly S/K, almost no D), so the code budget
then cut whole items (retention 0.72). Sample k plans per training chunk from the student, apply each without budget, judge
retention (Haiku), and score = length saved - 1.5 x (lost + partial/2 + 3 distorted)/n, best vs each clearly worse; the Haiku teacher plan joins the
pool when it was kept. Output: DPO rows {"session", "prompt", "chosen", "rejected", "weight"} for distill/sft_mobile_qat.py --dpo."""
import argparse, json, os, random, re, sys
from concurrent.futures import ThreadPoolExecutor
import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eval"))
from haiku_chat import client  # noqa: E402
from edit_plan import apply  # noqa: E402
from judge_retention import PROMPT as RPROMPT, V  # noqa: E402

LAM = 1.5   # one lost item of n costs 1.5/n of length: shorter wins only when it is nearly free
ITEM = re.compile(r"^(\d+)\. (.*)$")


def chunk_of(user):
    return [m.group(2) for m in map(ITEM.match, user.split("清單（", 1)[1].splitlines()[1:]) if m]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="data/train/edit_plan.jsonl")
    ap.add_argument("--url", required=True); ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--n-chunks", type=int, default=240); ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--lam", type=float, default=LAM); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-teacher", action="store_true", help="student samples only (on-policy round)")
    ap.add_argument("--samples", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.teacher)]
    random.seed(a.seed); random.shuffle(rows); rows = rows[:a.n_chunks]
    judge = client("haiku", "h", 3000)

    def judged(c, plan):
        got = apply(c, plan)
        for _ in range(3):
            m = re.search(r"\{.*\}", judge([{"role": "user", "content": RPROMPT.format(
                n=len(c), short="\n".join(got), orig="\n".join(f"{i + 1}. {s}" for i, s in enumerate(c)))}]), re.S)
            try:
                d = json.loads(m.group(0)); vs = [(d.get(str(i + 1)) or {}).get("v") for i in range(len(c))]
                if all(v in V for v in vs):
                    return {"plan": plan, "ratio": sum(map(len, got)) / sum(map(len, c)), "lost": vs.count("lost"),
                            "dist": vs.count("distorted"), "partial": vs.count("partial")}
            except (AttributeError, ValueError):
                pass
        return None

    def one(r):
        user = r["messages"][0]["content"]; c = chunk_of(user)
        if len(c) != r["n_in"]:
            return None
        cands = []
        for _ in range(a.k):
            q = requests.post(a.url + "/chat/completions", timeout=1800, json={
                "model": "x", "messages": [{"role": "user", "content": user}], "temperature": 1.0, "top_p": 0.95, "top_k": 64,
                "max_tokens": 2000, "chat_template_kwargs": {"enable_thinking": False}}).json()
            j = judged(c, q["choices"][0]["message"]["content"].strip())
            if j:
                cands.append(dict(j, src="student"))
        if r["keep"] and not a.no_teacher:
            cands.append({"plan": r["messages"][1]["content"], "ratio": r["chars_out"] / r["chars_in"], "lost": r["verdicts"].count("lost"),
                          "dist": r["verdicts"].count("distorted"), "partial": r["verdicts"].count("partial"), "src": "teacher"})
        return {"id": r["id"], "user": user, "n": len(c), "cands": cands}

    prev = [json.loads(l) for l in open(a.samples)] if os.path.exists(a.samples) else []   # resume
    done = {s["id"] for s in prev}
    rows = [r for r in rows if r["id"] not in done]
    with ThreadPoolExecutor(a.parallel) as ex, open(a.samples, "a") as fs:
        for s in ex.map(one, rows):
            if s:
                fs.write(json.dumps(s, ensure_ascii=False) + "\n"); fs.flush(); prev.append(s)
    out = []
    for s in prev:
        if len(s["cands"]) < 2:
            continue
        sc = lambda x: (1 - x["ratio"]) - a.lam * (x["lost"] + 0.5 * x["partial"] + 3 * x["dist"]) / s["n"]
        cs = sorted(s["cands"], key=sc, reverse=True)
        ch = cs[0]
        for x in cs[1:]:
            if sc(ch) - sc(x) < 0.03:
                continue
            out.append({"session": s["id"].split("/")[1].split("#")[0], "prompt": [{"role": "user", "content": s["user"]}],
                        "chosen": ch["plan"], "rejected": x["plan"], "weight": 1.0, "chosen_src": ch["src"],
                        "scores": [ch["ratio"], x["ratio"]]})
    with open(a.out, "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    print(f"pairs {len(out)}; chosen teacher {sum(r['chosen_src'] == 'teacher' for r in out)}; "
          f"mean chosen ratio {sum(r['scores'][0] for r in out) / max(1, len(out)):.2f} rejected {sum(r['scores'][1] for r in out) / max(1, len(out)):.2f}")


if __name__ == "__main__":
    main()
