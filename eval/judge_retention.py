"""Information retention of a compression pass (2026-10-27 study): for every item of the original 重點清單, does the
compressed list still convey it? Coverage vs gold can't see detail loss (q12 gold has ~6 points), so this is the
loss metric. Verdicts per original item: kept / partial (a detail such as a figure, name or reason dropped) / lost /
distorted (still there but with a changed figure, person or status). retention = (kept + partial/2) / n."""
import argparse, glob, json, os, re, sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from haiku_chat import client  # noqa: E402
from compress_pass import items  # noqa: E402

PROMPT = """下面是同一場會議的兩份重點清單：「精簡版」由「原版」改寫而成。請逐一檢查原版的第 1 到 {n} 則，判斷它的資訊是否仍保留在精簡版中（任何一則或多則合起來都算）。

判定：
- kept：該則的所有具體資訊（數字、金額、日期、人名、公司、決議、主張與理由）都在精簡版中。
- partial：主旨還在，但遺漏了某個具體細節。
- lost：精簡版完全沒有提到這件事。
- distorted：精簡版有提到，但數字、人物、立場或狀態被改錯（例如張冠李戴、把建議寫成決議）。

精簡版：
{short}

原版（待檢查）：
{orig}

只輸出 JSON：{{"1": {{"v": "kept|partial|lost|distorted", "why": "若非 kept，簡述缺了或錯了什麼"}}, ...}}"""

V = ("kept", "partial", "lost", "distorted")


def verify(chat, short, rows, batch=12):
    """2026-10-28: Haiku marks ~14 % of items lost on a near-copy (Sonnet 1 %). Re-judge only Haiku's lost/distorted items
    with a stronger judge (Sonnet low, quota-guarded) and take its verdict. rows: dicts with "item" and "v"; edited in place."""
    bad = [r for r in rows if r.get("v") in ("lost", "distorted")]
    for i in range(0, len(bad), batch):
        b = bad[i:i + batch]
        msg = PROMPT.format(n=len(b), short=short, orig="\n".join(f"{j+1}. {r['item']}" for j, r in enumerate(b)))
        for _ in range(3):
            m = re.search(r"\{.*\}", chat([{"role": "user", "content": msg}]), re.S)
            try:
                d = json.loads(m.group(0)); vs = [(d.get(str(j + 1)) or {}).get("v") for j in range(len(b))]
                if all(v in V for v in vs):
                    for r, v in zip(b, vs):
                        r["v0"], r["v"] = r["v"], v
                    break
            except (AttributeError, ValueError):
                pass
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True, help="runs/student/<original arm>")
    ap.add_argument("--short", required=True, help="runs/student/<compressed arm>")
    ap.add_argument("--judge-url", required=True)
    ap.add_argument("--judge-model", required=True)
    ap.add_argument("--verify-url", default="", help="re-judge lost/distorted items with this judge (e.g. sonnet)")
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    chat = client(a.judge_url, a.judge_model, 3000)
    vchat = client(a.verify_url, a.verify_url, 3000) if a.verify_url else None
    jobs = []
    for p in sorted(glob.glob(os.path.join(a.short, "*.json"))):
        sid = os.path.basename(p)[:-5]
        if json.load(open(p)).get("kept"):
            continue   # list was already short and left as is
        orig = items(json.load(open(os.path.join(a.orig, sid + ".json")))["prose"])
        short = "\n".join(items(json.load(open(p))["prose"]))
        jobs += [(sid, orig[i:i + a.batch], short) for i in range(0, len(orig), a.batch)]

    def one(job):
        sid, batch, short = job
        msg = PROMPT.format(n=len(batch), short=short, orig="\n".join(f"{i+1}. {s}" for i, s in enumerate(batch)))
        for _ in range(3):
            m = re.search(r"\{.*\}", chat([{"role": "user", "content": msg}]), re.S)
            try:
                d = json.loads(m.group(0))
                out = [{"id": sid, "item": s, **(d.get(str(i + 1)) or {"v": "error"})} for i, s in enumerate(batch)]
                if all(r.get("v") in V for r in out):
                    return verify(vchat, short, out) if vchat else out
            except (AttributeError, ValueError):
                pass
        return [{"id": sid, "item": s, "v": "error"} for s in batch]

    with ThreadPoolExecutor(a.parallel) as ex:
        rows = [r for rs in ex.map(one, jobs) for r in rs]
    ok = [r for r in rows if r["v"] in V]
    c = {k: sum(r["v"] == k for r in ok) / max(1, len(ok)) for k in V}
    sess = {r["id"] for r in ok}
    per = [sum((r["v"] == "kept") + (r["v"] == "partial") / 2 for r in ok if r["id"] == s) / sum(r["id"] == s for r in ok) for s in sess]
    rep = {"orig": a.orig, "short": a.short, "n_items": len(ok), "errors": len(rows) - len(ok), **c,
           "retention": sum(per) / max(1, len(per)), "rows": rows}
    json.dump(rep, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(f"{a.short}: retention {rep['retention']:.3f} | kept {c['kept']:.0%} partial {c['partial']:.0%} "
          f"lost {c['lost']:.0%} distorted {c['distorted']:.0%} | n={len(ok)} err={len(rows) - len(ok)}")


if __name__ == "__main__":
    main()
