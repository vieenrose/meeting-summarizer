"""2026-11-10 Gate for corrected-sentence SFT (plans/spark_dpo5.md stage C; arXiv 2511.03005): an editor (q38) rewrites flagged
on-policy sentences from the transcript excerpt + the judge's reason, keeping anchor and length; the judge prompt of
eval/judge_prose_tx.py re-judges them. Pass if <= 25 % stay contradicted. ASR wording is never corrected (user 2026-10-13).
Usage: rd_correct_gate.py --n 200 --out reports/spark_rdcorr_gate.json"""
import argparse, json, os, random, re, sys, collections
from concurrent.futures import ThreadPoolExecutor
import requests
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../eval"))
from eval.judge_prose_tx import PROMPT as JP, excerpt, retrieve, CITE  # noqa: E402
from summarizer.ingest import parse_line  # noqa: E402

EDIT = """你是會議紀要的校對員。以下是會議逐字稿片段（語音辨識結果）、一句紀要，以及查核員指出的問題。請只依據逐字稿片段改寫這一句，使它的每個事實都有依據。
規則：
- 只改有問題的部分（人名或機關、誰說的、數字、結果或立場）；其餘用詞保持不變。
- 人名、機關、數字一律照逐字稿片段中的寫法，不要自行修正辨識錯字，也不要寫片段裡沒有的內容。
- 片段無法確定是誰說的時，不要寫出發言者。
- 保留句尾的時間標記，長度與原句相近（±20%），只寫一句，以「。」結尾。
- 若整句在片段中完全沒有依據而無法改寫，只輸出：刪除

## 逐字稿片段
{excerpt}

## 原句
{sentence}

## 查核員指出的問題（{verdict}）
{why}

只輸出改寫後的句子："""
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=200); ap.add_argument("--out", required=True)
ap.add_argument("--url", default="http://127.0.0.1:8791/v1"); ap.add_argument("--prefix", default="rdb2"); ap.add_argument("--k", type=int, default=5)
a = ap.parse_args()
SPECS = {"moneyshow": "data/moneyshow/transcripts", "ivod": "data/v2/transcripts", "alimeeting": "data/alimeeting/transcripts", "aishell4": "data/aishell4/transcripts"}


def chat(p, mt):
    for _ in range(3):
        try:
            return requests.post(a.url + "/chat/completions", json={"model": "q38", "messages": [{"role": "user", "content": p}], "max_tokens": mt, "temperature": 0,
                                                                     "chat_template_kwargs": {"enable_thinking": False}}, timeout=600).json()["choices"][0]["message"]["content"].strip()
        except Exception:
            pass
    return ""


pool = []; lines = {}
for tag, tr in SPECS.items():
    for k in range(a.k):
        f = f"reports/spark/{a.prefix}-{tag}-s{k}-flat.json"
        if os.path.exists(f):
            pool += [dict(r, tag=tag, tr=tr) for r in json.load(open(f))["rows"] if r["verdict"] in ("contradicted", "unsupported")]
random.Random(0).shuffle(pool); pool = pool[:a.n]


def one(r):
    key = (r["tr"], r["id"])
    if key not in lines:
        lines[key] = [parse_line(l) for l in open(f"{r['tr']}/{r['id']}.txt", encoding="utf-8").read().splitlines() if l.strip()]
    ex = excerpt(r["sentence"], lines[key]) or retrieve(r["sentence"], lines[key])
    new = chat(EDIT.format(excerpt=ex, sentence=r["sentence"], verdict=r["verdict"], why=r.get("why", "")), 300).split("\n")[0].strip()
    out = dict(id=r["id"], tag=r["tag"], old=r["sentence"], old_verdict=r["verdict"], new=new)
    if not new or new.startswith("刪除"):
        return dict(out, verdict="deleted")
    old_c, new_c = CITE.findall(r["sentence"]), CITE.findall(new)
    out["anchor_kept"] = old_c == new_c; out["len_ratio"] = round(len(new) / len(r["sentence"]), 2)
    for _ in range(3):
        found = re.findall(r"\{[^{}]*\"verdict\"[^{}]*\}", chat(JP.format(excerpt=ex, sentence=new), 400))
        try:
            v = json.loads(found[-1])
            if v.get("verdict") in ("supported", "contradicted", "unsupported"):
                return dict(out, verdict=v["verdict"], why=v.get("why", ""))
        except (IndexError, json.JSONDecodeError):
            pass
    return dict(out, verdict="unparsed")


rows = list(ThreadPoolExecutor(6).map(one, pool))
json.dump(rows, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for name, sel in [("all", rows)] + [(t, [r for r in rows if r["tag"] == t]) for t in SPECS] + [("was " + v, [r for r in rows if r["old_verdict"] == v]) for v in ("contradicted", "unsupported")]:
    c = collections.Counter(r["verdict"] for r in sel); n = max(1, len(sel)); kept = [r for r in sel if "len_ratio" in r]
    print(f"{name}: n={len(sel)} " + " ".join(f"{k} {100 * c[k] / n:.0f}%" for k in ("supported", "contradicted", "unsupported", "deleted", "unparsed"))
          + (f" | anchor kept {100 * sum(r['anchor_kept'] for r in kept) / len(kept):.0f}% len ratio median {sorted(r['len_ratio'] for r in kept)[len(kept) // 2]}" if kept else ""))
