"""2026-11-15 round-4 candidate 2 (no training): Bolt checks each sentence of its own summary and rewrites the flagged ones.
Check = same prompt + excerpt as the q38 judge (eval/judge_prose_tx.py), score = P(contradicted) on the forced '{"verdict": "' prefix
(AUC 0.80 vs q38, reports/v5_selfcheck_auc.json). Flagged (score >= --thr) -> Bolt rewrites the sentence from the excerpt, keeping
the [mm:ss] citations, or deletes it ("刪除"). Section lines (#) untouched. Output = same run format ({"prose": ...}).
Usage: v5_check_rewrite.py IN_RUN_DIR OUT_RUN_DIR TRANSCRIPTS [--bolt http://127.0.0.1:8799] [--thr 0.5]
"""
import argparse, glob, json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
import requests
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval"))
import judge_prose_tx as J  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("tr")
ap.add_argument("--bolt", default="http://127.0.0.1:8799"); ap.add_argument("--thr", type=float, default=0.5); ap.add_argument("--par", type=int, default=4); ap.add_argument("--skip-done", action="store_true")
ap.add_argument("--recheck", default="", help="BEFORE,AFTER: cascade, flagged sentences re-checked + rewritten on this wider excerpt")
ap.add_argument("--span", default="", help="BEFORE,AFTER seconds excerpt window (judge default 30,150; phone-cost variant 10,45)")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
if a.span:
    J.SPAN_BEFORE, J.SPAN_AFTER = map(int, a.span.split(","))
FIX = """你是會議紀要的校對員。以下是會議逐字稿的片段（語音辨識結果，可能有錯字、同音字），以及一句根據該會議寫的紀要，這句可能與片段有矛盾（數字或結果錯誤、張冠李戴、把建議寫成決議、把保留寫成通過）。

## 逐字稿片段
{excerpt}

## 待修正句子
{sentence}

請只根據片段把這句改寫成正確的一句繁體中文紀要，保留句中的時間戳引用（如 [12:34]），長度與原句相近；不要加入片段沒有的內容。
如果片段無法支持任何修正，只輸出「刪除」。只輸出改寫後的句子，不要其他文字。"""


def post(prompt, **kw):
    tpl = requests.post(f"{a.bolt}/apply-template", json={"messages": [{"role": "user", "content": prompt}]}).json()["prompt"]
    return requests.post(f"{a.bolt}/completion", json=dict(prompt=tpl + kw.pop("prefix", ""), temperature=0, **kw)).json()


def check(sent, ex):
    o = post(J.PROMPT.format(excerpt=ex, sentence=sent), prefix='{"verdict": "', n_predict=1, n_probs=30)
    if "completion_probabilities" not in o:
        return 0.0
    p = {"sup": 0.0, "con": 0.0, "uns": 0.0}
    for t in o["completion_probabilities"][0].get("top_logprobs", []):
        s = t["token"].strip().lower()
        for k in p:
            if len(s) >= 2 and (k.startswith(s) or s.startswith(k)):
                p[k] += 2.718281828 ** t["logprob"]
    tot = sum(p.values())
    return p["con"] / tot if tot else 0.0


def fix(sent, ex):
    o = post(FIX.format(excerpt=ex, sentence=sent), n_predict=200)
    t = o.get("content", "").strip().split("\n")[0].strip()
    if not t or "刪除" in t[:4]:
        return ""
    return t if t.endswith(("。", "！", "？")) else t + "。"


import threading
_lk = threading.Lock()


def ex_at(span, s, lines):
    with _lk:
        old = J.SPAN_BEFORE, J.SPAN_AFTER
        J.SPAN_BEFORE, J.SPAN_AFTER = span
        try:
            return J.excerpt(s, lines) or J.retrieve(s, lines)
        finally:
            J.SPAN_BEFORE, J.SPAN_AFTER = old


def one(path):
    if a.skip_done and os.path.exists(f"{a.out}/{os.path.basename(path)}"):
        return json.load(open(f"{a.out}/{os.path.basename(path)}"))["check_rewrite"]
    sid = os.path.basename(path)[:-5]; d = json.load(open(path))
    lines = [J.parse_line(x) for x in open(f"{a.tr}/{sid}.txt", encoding="utf-8").read().splitlines() if x.strip()]
    st = dict(n=0, flag=0, deleted=0, rechk=0)
    out = []; edits = []
    for ln in d["prose"].split("\n"):
        if ln.lstrip().startswith("#") or not ln.strip():
            out.append(ln); continue
        for s in J.sentences(ln):
            ex = ex_at((J.SPAN_BEFORE, J.SPAN_AFTER), s, lines)
            st["n"] += 1
            if not ex or check(s, ex) < a.thr:
                continue
            if a.recheck:
                ex = ex_at(tuple(map(int, a.recheck.split(","))), s, lines); st["rechk"] += 1
                if check(s, ex) < a.thr:
                    continue
            st["flag"] += 1; new = fix(s, ex)
            edits.append(dict(orig=s, new=new, excerpt=ex))
            st["deleted"] += new == ""
            ln = ln.replace(s, new, 1)
        if ln.strip() in ("", "-", "- "):
            continue
        out.append(ln)
    prose = re.sub(r"\n{3,}", "\n\n", "\n".join(out))
    json.dump(dict(d, prose=prose, check_rewrite=st, edits=edits), open(f"{a.out}/{sid}.json", "w"), ensure_ascii=False, indent=1)
    return st


with ThreadPoolExecutor(a.par) as ex:
    S = list(ex.map(one, sorted(glob.glob(f"{a.inp}/*.json"))))
t = {k: sum(x[k] for x in S) for k in S[0]}
print(f"{os.path.basename(a.out)} sentences {t['n']} flagged {t['flag']} ({t['flag'] / max(1, t['n']):.0%}) deleted {t['deleted']} rechecked {t['rechk']}", flush=True)
