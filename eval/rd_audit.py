"""2026-11-10 issue #1: third-judge audit of the final RD targets (q38 + Haiku already deleted what they flagged).
Qwen3.8-Flash on OpenCode Go (agreement 0.84 with Haiku CLI, eval/judge_bake.py) judges N random sentences of runs/student/PREFIX-DOMAIN-c2.
Usage: rd_audit.py --prefix rdt2 --n 40 moneyshow:data/moneyshow/transcripts ..."""
import argparse, collections, json, os, random, re, sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../scripts"))
import judge_prose_tx as J, synth_meeting as S
ap = argparse.ArgumentParser(); ap.add_argument("specs", nargs="+"); ap.add_argument("--prefix", default="rdt2"); ap.add_argument("--n", type=int, default=40)
ap.add_argument("--suffix", default="-c2"); ap.add_argument("--model", default="deepseek-v4.1-flash")  # qwen3.8-flash: Go 403 "Model access is disabled" 2026-11-10; ap.add_argument("--out", default="reports/spark/rd_audit.json")
ap.add_argument("--out", default="reports/spark/rd_audit.json")
a = ap.parse_args(); AN = re.compile(r"\[\d+(?::\d+)+\]"); res = []


def flat(prose):
    out = []
    for l in prose.splitlines():
        l = re.sub(r"^[-*]\s*", "", l.strip())
        if not l or l.startswith("#") or re.fullmatch(r"無[。.]?", l): continue
        out += [p.strip() for p in re.split(r"(?<=[。！？])", l + ("。" if l.endswith("]") else "")) if p.strip()]
    return out


def one(job):
    tag, sid, s, ex = job
    for _ in range(3):
        try:
            text, _, _ = S.go_chat(NS(model=a.model), J.PROMPT.format(excerpt=ex, sentence=s), 400, 0.0)
            m = re.findall(r"\{[^{}]*\"verdict\"[^{}]*\}", text)
            v = json.loads(m[-1])["verdict"] if m else ""
            if v in ("supported", "contradicted", "unsupported"): return dict(domain=tag, id=sid, sentence=s, verdict=v)
        except Exception as e:   # noqa: BLE001  network / parse
            print("error", str(e)[:120], flush=True)
    return dict(domain=tag, id=sid, sentence=s, verdict="unparsed")


jobs = []
for spec in a.specs:
    tag, tr = spec.split(":"); d = f"runs/student/{a.prefix}-{tag}{a.suffix}"; pool = []
    for f in sorted(os.listdir(d)):
        sid = f[:-5]; pool += [(sid, s) for s in flat(json.load(open(f"{d}/{f}", encoding="utf-8"))["prose"]) if AN.search(s)]
    for sid, s in random.Random(0).sample(pool, min(a.n, len(pool))):
        L = [J.parse_line(l) for l in open(f"{tr}/{sid}.txt", encoding="utf-8").read().splitlines() if l.strip()]
        jobs.append((tag, sid, s, J.excerpt(s, L) or J.retrieve(s, L)))
with ThreadPoolExecutor(6) as ex: res = list(ex.map(one, jobs))
json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for tag in dict.fromkeys(r["domain"] for r in res):
    c = collections.Counter(r["verdict"] for r in res if r["domain"] == tag); n = sum(c.values())
    print(tag, n, {k: f"{100 * v / n:.0f}%" for k, v in c.items()})
