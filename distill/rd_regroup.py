"""2026-11-09 issue #1 readability targets without new facts: a local teacher (q38) regroups the student's OWN judge-supported
sentences (best of K on-policy samples) into topic sections + decisions/actions at the proportional length. Code gates: every
anchor and number must come from the input, 3-6 topics, both closing sections, length within +-25 % of the target.
Usage: rd_regroup.py --specs TAG:TRANSCRIPTS ... --prefix dpo3s --k 8 --out-prefix rdt [--limit N]  (writes runs/student/OUTPREFIX-TAG/SID.json)"""
import argparse, json, os, re, requests
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
ap = argparse.ArgumentParser(); ap.add_argument("--specs", nargs="+"); ap.add_argument("--prefix", default="dpo3s"); ap.add_argument("--k", type=int, default=8)
ap.add_argument("--out-prefix", default="rdt"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--url", default="http://127.0.0.1:8791/v1"); ap.add_argument("--model", default="q38"); ap.add_argument("--parallel", type=int, default=3)
ap.add_argument("--union", action="store_true", help="source = supported sentences of all K samples (exact dedup, time order) instead of the best sample")
ap.add_argument("--notes", nargs="*", default=[], help="2026-11-10 stage D: TAG:DIR of teacher notes ({notes:[{ts,text}]}) added to the source sentences (coverage: the student's own sentences cap the target at what it already says)")
ap.add_argument("--len-a", type=int, default=400); ap.add_argument("--len-b", type=int, default=600, help="target = min(2200, A + B/h); unified rule = 800 500")
ap.add_argument("--split-prefix", default="data/split_rft_")
a = ap.parse_args()
NOTES = dict(x.split(":") for x in a.notes)
AN = re.compile(r"\[(\d+(?::\d+)+)\]"); NUM = re.compile(r"\d+(?:\.\d+)?|[一二三四五六七八九十百千萬億兩]{2,}")
sec = lambda t: sum(int(x) * 60 ** i for i, x in enumerate(reversed(t.split(":"))))
P = """下面是一場會議的重點句，每句都已查證屬實，結尾的 [分:秒] 是出處。請把它們改寫成一份易讀的會議摘要，讓沒參加會議的人能快速掌握重點：
- 依主題組織，不要依時間排列。分成 3 至 6 個主題，每個主題以獨立一行「## 主題名稱」開頭（標題中不放時間），下面用 2 至 5 句連貫的段落說明，寫成通順的文句。
- 最後加上「## 決定」與「## 待辦」兩節，各用「- 」條列；只有重點句中明確表示決定、通過或要執行的事項才列入，沒有就只寫「- 無」。
- 全文最多 {hi} 字；重點句足夠時要寫到接近上限；重點句不足時寧可寫短，絕不湊字數。內容超過篇幅時，保留最重要的句子，並讓前段、中段、後段都有內容。
- 不要寫評論、意義、影響或建議（例如「有助於」「值得關注」「顯示出」「反映了」「被認為」），除非重點句本身這樣說。
- 可以把同一段討論中相關的兩句合併成一句，但不得加入重點句以外的任何資訊、數字、人名或推論；數字逐字照抄。
- 保留原句的語氣與主張強度：原句是「提出」「建議」「討論」「認為」「可能」的，改寫後不得變成「需」「決定」「確認」「實施」或已完成的事實；主詞也不得更換或新增。
- 每一句（含條列）只在結尾放一個時間錨點，最多兩個重點句合併時也只放一個錨點，且必須沿用對應重點句的錨點，格式「……[分:秒]。」，錨點不可放在句首。
- 只輸出摘要本身。

重點句：
{s}"""


def target(tx):
    ts = [sec(m) for m in re.findall(r"^\[(\d+(?::\d+)+)\]", tx, re.M)] or [0]
    return min(2200, a.len_a + round(a.len_b / 100 * (max(ts) - min(ts)) / 3600) * 100)


def span(tx):
    ts = [sec(m) for m in re.findall(r"^\[(\d+(?::\d+)+)\]", tx, re.M)] or [0]
    return min(ts), max(1, max(ts) - min(ts) + 1)


def quarter(x, t0, sp):
    return max(0, min(3, (sec(x) - t0) * 4 // sp))


def balance(rs, T, t0, sp):
    """Review B1: at most T/70 sentences per quarter (about 2x what a quarter of the summary can hold), evenly spaced in time, so a front-loaded union cannot produce a front-loaded target."""
    per = max(4, T // 70); qs = [[], [], [], []]
    for r in rs:
        qs[quarter(AN.search(r["sentence"]).group(1), t0, sp)].append(r)
    ev = lambda q, n: [q[i * len(q) // n] if len(q) > n else q[i] for i in range(min(n, len(q)))]
    if not any(r.get("note") for r in rs):
        return [x for q in qs for x in ev(q, per)]
    out = []   # stage D review 1: teacher notes first (all, up to the cap), the student's own sentences only fill a quarter up to per/2
    for q in qs:
        nt = ev([r for r in q if r.get("note")], per); out += sorted(nt + ev([r for r in q if not r.get("note")], max(0, per // 2 - len(nt))), key=lambda r: sec(AN.search(r["sentence"]).group(1)))
    return out


def gate(o, src, T, t0, sp):
    h = re.findall(r"^##\s*(.+)$", o, re.M); topics = [x for x in h if x.strip() not in ("決定", "待辦")]
    n = len(re.sub(r"\[\d+(?::\d+)+\]|\s|#|-", "", o))
    if not 3 <= len(topics) <= 6 or not {"決定", "待辦"} <= {x.strip() for x in h}: return "sections"
    if any(AN.search(x) for x in h): return "anchor_in_header"
    if re.search(r"^(?:-\s*)?\[\d", o, re.M): return "leading_anchor"
    lo = max(.4, min(.7, .8 * len(AN.sub("", src)) / T))   # thin source: accept shorter, the prompt says never pad
    if not lo * T <= n <= 1.6 * T: return f"length_{n / T:.2f}"   # the two judge filters then remove 30-40 %
    if re.search(r"(?:\[\d+(?::\d+)+\][\s、，,]*){2,}", o): return "multi_anchor"
    if "依主題組織" in o or "重點句" in o: return "prompt_leak"
    if set(AN.findall(o)) - set(AN.findall(src)): return "new_anchor"
    if set(NUM.findall(AN.sub("", o))) - set(NUM.findall(AN.sub("", src))): return "new_number"
    have = Counter(quarter(x, t0, sp) for x in AN.findall(src)); got = Counter(quarter(x, t0, sp) for x in AN.findall(o)); tot = sum(got.values())
    if any(have[q] < 3 for q in range(4)): return "thin_quarter"   # the samples never reached this part of the meeting
    if any(got[q] < .1 * tot for q in range(4)): return "quarters"   # review B1
    return ""


def one(job):
    tag, tr, sid, best = job; o = f"runs/student/{a.out_prefix}-{tag}/{sid}.json"
    if os.path.exists(o): return "exists"
    tx = open(f"{tr}/{sid}.txt", encoding="utf-8").read(); T = target(tx); t0, sp = span(tx); why = "empty"
    src = "\n".join(r["sentence"].replace("**", "") for r in balance([r for r in best if r["verdict"] == "supported" and AN.search(r["sentence"])], T, t0, sp))
    for seed in range(3):
        r = requests.post(a.url + "/chat/completions", json={"model": a.model, "messages": [{"role": "user", "content": P.format(hi=int(T * 1.1), s=src)}], "temperature": 0.3, "seed": seed, "max_tokens": 4000, "chat_template_kwargs": {"enable_thinking": False}}, timeout=3600).json()
        t = (r["choices"][0]["message"].get("content") or "").strip() if "choices" in r else ""
        why = gate(t, src, T, t0, sp) if t else "empty"
        if not why:
            json.dump({"prose": t, "source_sample": src, "kept_anchors": sorted(set(AN.findall(t)))}, open(o, "w", encoding="utf-8"), ensure_ascii=False); return "ok"
    print("REJECT", sid, why, re.findall(r"^#+\s*.+$", t, re.M)[:9], flush=True)
    return why


jobs = []
for spec in a.specs:
    tag, tr = spec.split(":"); os.makedirs(f"runs/student/{a.out_prefix}-{tag}", exist_ok=True); by = {}
    for k in range(a.k):
        f = f"reports/spark/{a.prefix}-{tag}-s{k}.json"
        if os.path.exists(f):
            for r in json.load(open(f))["rows"]: by.setdefault((r["id"], k), []).append(r)
    sids = json.load(open(f"{a.split_prefix}{tag}.json"))["heldout"]
    picked = []
    for sid in sids:
        c = [rs for k in range(a.k) if (rs := by.get((sid, k)))]
        nf = f"{NOTES[tag]}/{sid}.json" if tag in NOTES else ""
        if nf and os.path.exists(nf):   # teacher notes first: setdefault keeps them on an exact duplicate
            c = [[{"sentence": re.sub(r"[。\s]*$", "", re.sub(r"^(?:發言者|講者|主持人|與會者)\s*[:：]\s*", "", n["text"])) + f"[{n['ts']}]。", "verdict": "supported", "note": 1} for n in json.load(open(nf, encoding="utf-8"))["notes"] if n.get("ts") and n.get("text")]] + c
        if c:
            sc = lambda rs: (v := Counter(r["verdict"] for r in rs))["supported"] - 3 * v["contradicted"] - 2 * v["unsupported"]
            if a.union:
                u = {}
                for rs in c:
                    for r in rs:
                        if r["verdict"] == "supported" and AN.search(r["sentence"]):
                            u.setdefault(AN.sub("", r["sentence"]).strip(), r)
                picked.append((tag, tr, sid, sorted(u.values(), key=lambda r: sec(AN.search(r["sentence"]).group(1))))); continue
            picked.append((tag, tr, sid, max(c, key=sc)))
    jobs += picked[:a.limit] if a.limit else picked
with ThreadPoolExecutor(a.parallel) as ex:
    print(dict(Counter(ex.map(one, jobs))))
