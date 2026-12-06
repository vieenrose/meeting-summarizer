"""Round-2 compression DPO pairs (2026-10-28) from already-judged samples (compress_dpo_pairs.py --samples cache), with
three changes from round 1 (research notes, final-compression-pass memory):
1. 2-stage judge: items Haiku marked lost/distorted are re-judged by Sonnet (eval/judge_retention.verify, quota-guarded);
   the verified samples are cached in --verified so a rerun costs nothing.
2. Length is a constraint, not a reward: utility = gate + retention - 0.1 x length ratio (the gate already demands
   >= 20 % shorter; the small length term only breaks retention ties), so a sample can no longer win by dropping facts.
3. All k samples are used: every pair (a, b) with chosen a gated and u(a) - u(b) >= --min-gap, weighted by
   min(1, gap / 0.3). Chunks with no gated sample fall back to the gated Haiku teacher reply as chosen."""
import argparse, glob, json, os, sys
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eval"))
from compress_teacher import SRC, gate  # noqa: E402
from compress_pass import PROMPT_GROUPED, chunks, items  # noqa: E402
from judge_retention import verify  # noqa: E402
from haiku_chat import client  # noqa: E402


def ret(r):
    v = r["verdicts"]
    return (v.count("kept") + v.count("partial") / 2) / r["n_in"]


def util(r):
    return float(r["keep"]) + ret(r) - 0.1 * r["chars_out"] / max(1, r["chars_in"])


REPAIR = """下面是一份會議重點清單（原清單）與一份精簡版。精簡版漏掉或寫錯了部分事實。請以最小幅度修改精簡版：補回標為「漏掉」的
事實、改正標為「寫錯」的內容，其餘文字與分組盡量不動。總字數必須在 {budget} 字以內（原清單的 75%）：刪去贅字、合併重複，次要細節可省略，但數字、人名、決議不可刪。每則以原清單的 [分:秒] 開頭。只輸出修改後的精簡版。

原清單：
{orig}

精簡版：
{short}

漏掉：
{lost}

寫錯：
{bad}"""


def repair_all(a, by, src, chat):   # one Haiku edit per failed chunk (r3: 86/87 failed only the length gate -> r4 prompt sets a 75 % char budget), cached in --verified as src "repair"
    from compress_teacher import anchors_ok
    haiku = client("haiku", "haiku", 3000)
    todo = [(jid, max(rs, key=util)) for jid, rs in by.items()
            if not any(r["keep"] for r in rs) and not any(r.get("src") == "repair" for r in rs) and items(max(rs, key=util)["reply"])]

    def one(x):
        jid, b = x; c = src[jid]
        out = haiku([{"role": "user", "content": REPAIR.format(budget=int(0.75 * sum(map(len, c))), orig="\n".join(c), short=b["reply"],
              lost="\n".join(s for s, v in zip(c, b["verdicts"]) if v == "lost") or "（無）",
              bad="\n".join(s for s, v in zip(c, b["verdicts"]) if v == "distorted") or "（無）")}]).strip()
        got = items(out)
        r = {"id": jid, "j": -1, "reply": out, "src": "repair", "n_in": len(c), "n_out": len(got), "chars_in": sum(map(len, c)),
             "chars_out": sum(map(len, got)), "anchors_ok": anchors_ok(c, got), "verdicts": ["lost"] * len(c)}
        if got:
            rows = [{"item": s, "v": "lost"} for s in c]   # full 2-stage judge: Haiku all items, Sonnet re-checks lost/distorted
            for i in range(0, len(rows), 12):
                verify(haiku, "\n".join(got), rows[i:i + 12])
            verify(chat, "\n".join(got), rows)
            r["verdicts"] = [x["v"] for x in rows]
        r["keep"] = gate(r)
        return r

    with ThreadPoolExecutor(a.parallel) as ex, open(a.verified, "a") as fo:
        for r in ex.map(one, todo):
            fo.write(json.dumps(r, ensure_ascii=False) + "\n"); fo.flush(); by[r["id"]].append(r)
    print(f"repair: {len(todo)} tried, {sum(r[-1].get('keep', False) for r in by.values() if r[-1].get('src') == 'repair')} gated", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", nargs="+", required=True)
    ap.add_argument("--verified", required=True, help="jsonl cache of 2-stage verified samples")
    ap.add_argument("--verify-url", default="sonnet")
    ap.add_argument("--teacher", default="data/train/compress_teacher.jsonl")
    ap.add_argument("--ratio", type=float, default=0.75)
    ap.add_argument("--chunk-chars", type=int, default=1600)
    ap.add_argument("--min-gap", type=float, default=0.1)
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--repair", action="store_true", help="chunks with no gated sample: Haiku minimally fixes the best "
                    "student sample (lost/distorted items), judged 2-stage; a gated repair becomes the chosen reply")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src = {}
    for pat in SRC:
        for f in sorted(glob.glob(f"runs/student/{pat}/*.json")):
            it = items(json.load(open(f)).get("prose", ""))
            for j, c in enumerate(chunks(it, a.chunk_chars)) if len(it) >= 8 else ():
                src[f"{f.split('/')[-2]}/{os.path.basename(f)[:-5]}#{j}"] = c
    have = {}
    if os.path.exists(a.verified):
        for l in open(a.verified):
            r = json.loads(l); have[(r["id"], r["j"], r["reply"])] = r
    todo = [json.loads(l) for p in a.samples for l in open(p)]
    todo = [r for r in todo if (r["id"], r["j"], r["reply"]) not in have]
    chat = client(a.verify_url, a.verify_url)

    def one(r):
        got = items(r["reply"])
        if got and any(v in ("lost", "distorted") for v in r["verdicts"]):
            rows = [{"item": s, "v": v} for s, v in zip(src[r["id"]], r["verdicts"])]
            verify(chat, "\n".join(got), rows)
            r["v_haiku"], r["verdicts"] = r["verdicts"], [x["v"] for x in rows]
        r["keep"] = gate(r)
        return r

    with ThreadPoolExecutor(a.parallel) as ex, open(a.verified, "a") as fo:
        for n, r in enumerate(ex.map(one, todo)):
            fo.write(json.dumps(r, ensure_ascii=False) + "\n"); fo.flush(); have[(r["id"], r["j"], r["reply"])] = r
            if n % 50 == 0:
                print("verified", n, len(todo), flush=True)
    by = {}
    for r in have.values():
        by.setdefault(r["id"], []).append(r)
    teach = {}
    if os.path.exists(a.teacher):
        for l in open(a.teacher):
            t = json.loads(l)
            if t["keep"]:
                teach[t["id"]] = {"reply": t["messages"][1]["content"], "keep": True, "verdicts": t["verdicts"], "n_in": t["n_in"],
                                  "chars_in": t["chars_in"], "chars_out": t["chars_out"], "src": "teacher"}
    if a.repair:
        repair_all(a, by, src, chat)
    pairs, nk = [], 0
    for jid, rs in by.items():
        c = src[jid]; k = max(1, round(len(c) * a.ratio))
        user = PROMPT_GROUPED.format(k=k, n=len(c), items="\n".join(c))
        fix = [r for r in rs if r.get("src") == "repair"]
        rs = [r for r in rs if r.get("src") != "repair"]
        cand = rs + (fix or ([teach[jid]] if jid in teach else [])) * (not any(r["keep"] for r in rs))
        nk += any(r["keep"] for r in rs)
        for x, y in combinations(cand, 2):
            hi, lo = (x, y) if util(x) >= util(y) else (y, x)
            gap = util(hi) - util(lo)
            if hi["keep"] and gap >= a.min_gap and lo.get("src") not in ("teacher", "repair") and hi["reply"] != lo["reply"]:
                pairs.append({"session": jid.split("/")[1].split("#")[0], "prompt": [{"role": "user", "content": user}],
                              "chosen": hi["reply"], "rejected": lo["reply"], "weight": round(min(1.0, gap / 0.3), 3),
                              "scores": [round(util(hi), 3), round(util(lo), 3)], "chosen_src": hi.get("src", "student")})
    with open(a.out, "w") as f:
        f.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs)
    st = [p["chosen_src"] for p in pairs]
    print(f"{len(pairs)} pairs from {len(by)} chunks ({nk} with a gated student sample; chosen: {st.count('student')} student, "
          f"{st.count('teacher')} teacher; mean weight {sum(p['weight'] for p in pairs) / max(1, len(pairs)):.2f})")


if __name__ == "__main__":
    main()
