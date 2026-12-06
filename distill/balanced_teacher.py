"""Time-balanced one-pass targets (2026-11-07): the teacher summarizes consecutive ~10-minute windows, one sentence per 2 minutes of meeting, and code assembles them in time order. Sentences whose anchor is not a timestamp of their own window are dropped.
Output: one JSON {"prose", "n_windows", "n_dropped"} per session, the run format of eval/judge_prose*.py. Usage: balanced_teacher.py --split S --transcripts DIR --out DIR [--url U --model M] [--minutes 10]"""
import argparse, json, os, re
from concurrent.futures import ThreadPoolExecutor
import requests

PROMPT = """以下是一場會議其中一段的逐字稿（含時間戳與講者）。請用繁體中文寫出這一段的重點，共 {n} 句，每句一行：
- 每一句只陳述一個事實（一個數字、一個主張或一個決定），句子簡短（約 15 至 40 字）。
- 每一句結尾都必須附上時間錨點「[分:秒]」，錨點是這段逐字稿中直接說出該事實的那一行的時間。
- 只寫逐字稿中明確出現的內容，不得推測；這段若沒有 {n} 個實質內容，就少寫幾句，不要湊數，也不要寫客套、程序性的話。
- 只有明確表示同意、通過或定案時，才寫「決定」「達成共識」；否則寫「提出」「建議」「討論」。
- 只有逐字稿中明確說出的講者、部門或職稱才可作為主詞；不確定是誰說的，就不寫主詞，也不要寫「會中提到」。
- 數字、金額、日期、百分比必須逐字照抄原文。
- 只輸出這些句子，不要標題、不要編號。

逐字稿：
{tx}"""
TS = re.compile(r"^\[(\d+(?::\d+)+)\]")
ANCHOR = re.compile(r"\[(\d+(?::\d+)+)\]\s*[。！？]?\s*$")
sec = lambda t: sum(int(x) * 60 ** i for i, x in enumerate(reversed(t.split(":"))))


def windows(tx, minutes):
    rows = [(m.group(1), l) for l in tx.splitlines() if (m := TS.match(l))]
    t0, t1 = sec(rows[0][0]), max(sec(r[0]) for r in rows)
    k = max(1, round((t1 - t0) / (minutes * 60)))
    out = [[] for _ in range(k)]
    for t, l in rows:
        out[min(k - 1, max(0, (sec(t) - t0) * k // max(1, t1 - t0 + 1)))].append((t, l))
    return [w for w in out if w], (t1 - t0) / k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True); ap.add_argument("--transcripts", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8791/v1"); ap.add_argument("--model", default="q38")
    ap.add_argument("--minutes", type=float, default=10); ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chars-per", type=int, default=0, help="one sentence per this many transcript characters, instead of one per 2 minutes")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    sessions = json.load(open(a.split))["heldout" if "heldout" in json.load(open(a.split)) else "train"]
    sessions = sessions[:a.limit] if a.limit else sessions

    def one(w, n):
        r = requests.post(a.url + "/chat/completions", timeout=1800, json={"model": a.model, "temperature": 0, "max_tokens": 1200,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": PROMPT.format(n=n, tx="\n".join(l for _, l in w))}]})
        if r.status_code == 400 and len(w) > 1:   # window over the server's context: dense talk, split it
            h = len(w) // 2
            x, y = one(w[:h], max(1, n // 2)), one(w[h:], max(1, n - n // 2))
            return x[0] + y[0], x[1] + y[1]
        r.raise_for_status()
        ok, bad, stamps = [], 0, {t for t, _ in w}
        for line in r.json()["choices"][0]["message"]["content"].splitlines():
            line = line.strip()
            if not line:
                continue
            m = ANCHOR.search(line)
            if m and m.group(1) in stamps:
                ok.append(line[:m.start()].rstrip(" 。！？，") + f" [{m.group(1)}]。")   # the judges split sentences on 。
            else:
                bad += 1
        return ok, bad

    with ThreadPoolExecutor(a.parallel) as ex:
        for sid in sessions:
            o = os.path.join(a.out, sid + ".json")
            if os.path.exists(o):
                continue
            ws, seconds = windows(open(os.path.join(a.transcripts, sid + ".txt")).read(), a.minutes)
            res = list(ex.map(lambda w: one(w, max(1, round(sum(len(l) for _, l in w) / a.chars_per) if a.chars_per else round(seconds / 120))), ws))
            json.dump({"prose": "\n".join(s for ok, _ in res for s in ok), "n_windows": len(ws), "n_dropped": sum(b for _, b in res)},
                      open(o, "w", encoding="utf-8"), ensure_ascii=False)
            print(sid, len(ws), sum(len(ok) for ok, _ in res), sum(b for _, b in res), flush=True)


if __name__ == "__main__":
    main()
