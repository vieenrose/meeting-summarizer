"""Final compression pass (2026-10-27 study): the same on-device model re-reads its own 重點清單 and writes a shorter one
that keeps every fact. Input/output: runs/student/<arm>/<sid>.json {"prose"}; items keep the [m:ss] citation format so
judge_prose / judge_prose_tx score the result exactly like the original."""
import argparse, glob, json, os, re, concurrent.futures as cf
import requests

PROMPT = """以下是一場會議的重點清單，每則以 [分:秒] 開頭。清單太長，請改寫成更精簡的版本：

規則：
1. 合併重複或講同一件事的項目；同一主題的連續細節合併成一則。
2. 保留所有不同的事實：數字、金額、日期、人名、公司名、決議、主張與理由都不可遺漏或改動。
3. 誰說的、誰主張的必須與原清單一致，不可張冠李戴；不確定就保留原句。
4. 不可加入原清單沒有的內容，不可推測。
5. 每則一行，以該則最早的時間 [分:秒] 開頭，句子簡短。
6. 最多 {k} 則。

只輸出「重點清單」標題與清單本身。

原清單（{n} 則）：
{items}"""

# c1 (2026-10-27): same rules, but items grouped under short topic headings for readability. The judged "prose" keeps
# only the cited items; "display" keeps the headings.
PROMPT_GROUPED = PROMPT.replace("6. 最多 {k} 則。", "6. 最多 {k} 則。\n7. 依主題分組：每組先寫一行「## 主題」（10 字內），其下列出該主題的項目；組內依時間排序。").replace(
    "只輸出「重點清單」標題與清單本身。", "只輸出分組後的清單本身。")
STYLE = os.environ.get("COMPRESS_STYLE", "flat")
TEMP = float(os.environ.get("COMPRESS_TEMP", "1.0"))
# length-conditioned pass (2026-10-29): the prompt states a char budget; training rows carry the reply's real length
TARGET = "\n\n目標長度：全部項目合計約 {c} 字。"
TARGET_RATIO = float(os.environ.get("COMPRESS_TARGET", "0"))
ITEM = re.compile(r"^\s*\[\d+:\d{2}(?::\d{2})?\]")


def items(prose):   # tolerate markdown the model adds (bold, bullets)
    ls = (re.sub(r"^[\s*\-•\d.]*?(?=\[)", "", l.replace("**", "")).strip() for l in prose.splitlines())
    return [l for l in ls if ITEM.match(l)]


def chunks(it, cap):   # balanced consecutive groups of at most ~cap chars: the phone context is 4k tokens
    m = -(-sum(map(len, it)) // cap)
    per, out, cur, done = sum(map(len, it)) / m, [], [], 0
    for l in it:
        if cur and len(out) < m - 1 and done + len(l) / 2 > per * (len(out) + 1):
            out.append(cur); cur = []
        cur.append(l); done += len(l)
    return out + [cur]


def call(url, model, it, k, max_tokens):
    msg = (PROMPT_GROUPED if STYLE == "grouped" else PROMPT).format(k=k, n=len(it), items="\n".join(it))
    if TARGET_RATIO:
        msg += TARGET.format(c=round(sum(map(len, it)) * TARGET_RATIO, -1))
    r = requests.post(url + "/chat/completions", timeout=1800, json={
        "model": model, "messages": [{"role": "user", "content": msg}], "temperature": TEMP, "top_p": 0.95, "top_k": 64, "max_tokens": max_tokens,
        "repeat_penalty": 1.0,
        "chat_template_kwargs": {"enable_thinking": False}}).json()
    c = r["choices"][0]
    return c["message"]["content"], {**(r.get("usage") or {}), "finish": c.get("finish_reason")}


def run(url, model, sid, src, out, ratio, floor, max_tokens, cap):
    o = os.path.join(out, sid + ".json")
    if os.path.exists(o):
        return sid, "skip"
    it = items(json.load(open(src))["prose"])
    k = max(floor, round(len(it) * ratio))
    if len(it) <= k:   # already short: keep as is
        json.dump({"prose": "重點清單\n\n" + "\n\n".join(it), "n_in": len(it), "k": k, "kept": True}, open(o, "w"), ensure_ascii=False)
        return sid, f"{len(it)} kept"
    raws, got, usage = [], [], []
    for c in chunks(it, cap):
        txt, u = call(url, model, c, max(1, round(len(c) * k / len(it))), max_tokens)
        raws.append(txt); got += items(txt); usage.append(u)
    disp = [l.strip() for t in raws for l in t.replace("**", "").splitlines() if l.strip().startswith("#") or ITEM.match(l.strip())]
    json.dump({"raw": "\n\n=====\n\n".join(raws), "display": "\n".join(disp), "prose": "重點清單\n\n" + "\n\n".join(got), "n_in": len(it), "k": k, "n_out": len(got),
               "chunks": len(raws), "truncated": sum(u.get("finish") == "length" for u in usage), "chars_in": sum(map(len, it)), "chars_out": sum(map(len, got)), "usage": usage},
              open(o, "w"), ensure_ascii=False)
    return sid, f"{len(it)}->{len(got)} (k={k}, {len(raws)} chunks)"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="runs/student/<arm>")
    ap.add_argument("--out", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="x")
    ap.add_argument("--ratio", type=float, default=0.5, help="target item count = ratio x input items")
    ap.add_argument("--floor", type=int, default=15, help="never ask for fewer items than this")
    ap.add_argument("--max-tokens", type=int, default=4000)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--chunk-chars", type=int, default=1600, help="compress at most this many list chars per call (4k ctx)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fs = sorted(glob.glob(os.path.join(a.src, "*.json")))
    with cf.ThreadPoolExecutor(a.parallel) as ex:
        for sid, s in ex.map(lambda f: run(a.url, a.model, os.path.basename(f)[:-5], f, a.out, a.ratio, a.floor, a.max_tokens, a.chunk_chars), fs):
            print(sid, s, flush=True)
