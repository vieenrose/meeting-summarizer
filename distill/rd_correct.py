"""2026-11-10 Stage C (plans/spark_dpo5.md): like rd_filter.py, but a flagged sentence is first REWRITTEN by the editor of
rd_correct_gate.py (q38, transcript excerpt + judge reason), up to --passes times, and kept only if the judge then says supported
AND the code checks pass (independent review 2026-11-10): same anchors, length ratio 0.8-1.2, no new S<n> speaker tag, every
number present in the excerpt or the old sentence, <= 15 % of its character bigrams outside old sentence + excerpt (no invented
or ASR-"corrected" wording), not a pure trim, not a near-verbatim copy of the excerpt. Anything else is deleted as before.
Usage: rd_correct.py SRC VERDICTS.json DST --transcripts TR [--max-drop 0.2]"""
import argparse, json, os, re, sys, difflib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import requests
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../eval"))
from eval.judge_prose_tx import PROMPT as JP, excerpt, retrieve, CITE  # noqa: E402
from summarizer.ingest import parse_line  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("verdicts"); ap.add_argument("dst"); ap.add_argument("--transcripts", required=True)
ap.add_argument("--max-drop", type=float, default=0.2); ap.add_argument("--passes", type=int, default=2); ap.add_argument("--url", default="http://127.0.0.1:8791/v1"); ap.add_argument("--parallel", type=int, default=8)
a = ap.parse_args(); os.makedirs(a.dst, exist_ok=True)
_s = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rd_correct_gate.py"), encoding="utf-8").read()
EDIT = re.search(r'EDIT = """(.*?)"""', _s, re.S).group(1)
AN = re.compile(r"\[(\d+(?::\d+)+)\]"); sec = lambda t: sum(int(x) * 60 ** i for i, x in enumerate(reversed(t.split(":"))))
Q = """會議逐字稿片段：
{w}

摘要條目：{s}
這個條目在片段中是否對應會議明確作出的決定、通過事項，或有人承諾/被指派要做的事？單純的建議、意見、討論、質詢或個人看法都算否。只回答「是」或「否」。"""
st = Counter(); LINES = {}; RAW = {}


def chat(p, mt):
    for _ in range(3):
        try:
            return requests.post(a.url + "/chat/completions", json={"model": "q38", "messages": [{"role": "user", "content": p}], "max_tokens": mt, "temperature": 0,
                                                                     "chat_template_kwargs": {"enable_thinking": False}}, timeout=600).json()["choices"][0]["message"]["content"].strip()
        except Exception:
            pass
    return ""


def commitment(item, sid):
    m = AN.search(item)
    if not m: return False
    t = sec(m.group(1)); w = [l for l in RAW[sid] if AN.match(l) and abs(sec(AN.match(l).group(1)) - t) <= 90]
    return chat(Q.format(w="\n".join(w), s=AN.sub("", item)), 8).startswith("是")


bg = lambda t: {t[i:i + 2] for i in range(len(t) - 1)}
body = lambda s: re.sub(r"\s+", "", CITE.sub("", s))


def code_ok(old, new, ex):
    if CITE.findall(old) != CITE.findall(new): return "anchor"
    bo, bn = body(old), body(new)
    if not 0.8 <= len(new) / len(old) <= 1.2: return "length"
    if set(re.findall(r"S\d+", new)) - set(re.findall(r"S\d+", old)): return "stag"
    exn = re.sub(r"\s+", "", ex)
    if any(d not in exn and d not in bo for d in re.findall(r"\d+(?:\.\d+)?", bn)): return "number"
    nb = bg(bn)
    if nb and len(nb - bg(bo) - bg(exn)) / len(nb) > 0.15: return "invented"
    if nb <= bg(bo) and len(bn) < 0.95 * len(bo): return "trim"
    m = difflib.SequenceMatcher(None, bn, exn, autojunk=False).find_longest_match(0, len(bn), 0, len(exn))
    if m.size > 0.7 * len(bn): return "copy"
    return ""


HINT = {"anchor": "必須保留原句的時間標記，不可更改或增減", "length": "長度必須與原句相近（±20%）", "stag": "不要加入 S1、S2 這類發言者代號",
        "number": "數字必須是片段中出現的寫法", "invented": "不要使用片段和原句都沒有的詞", "trim": "不要只刪字，要依片段改正", "copy": "不要照抄逐字稿，要寫成紀要句"}


def fix(job):
    """job = (sid, sentence, verdict, why) -> corrected sentence or None."""
    sid, s, v, why = job
    ex = excerpt(s, LINES[sid]) or retrieve(s, LINES[sid])
    if not ex: return None, "no_excerpt"
    cur, res, why0 = s, "judge", why
    for _ in range(a.passes):
        new = chat(EDIT.format(excerpt=ex, sentence=cur, verdict=v, why=why), 300).split("\n")[0].strip()
        if not new or new.startswith("刪除"): return None, "editor_delete"
        bad = code_ok(s, new, ex)
        if bad:   # retry once with the reason (temperature 0: the same prompt would give the same rewrite)
            res = bad; why = why0 + "（上次的改寫不合格：" + HINT[bad] + "）"; continue
        found = re.findall(r"\{[^{}]*\"verdict\"[^{}]*\}", chat(JP.format(excerpt=ex, sentence=new), 400))
        try:
            j = json.loads(found[-1])
        except (IndexError, json.JSONDecodeError):
            return None, "unparsed"
        if j.get("verdict") == "supported": return new, "fixed"
        cur, v, why, res = new, j.get("verdict", "unsupported"), j.get("why", ""), "judge"; why0 = why
    return None, res


V = {}
for r in json.load(open(a.verdicts))["rows"]:
    V[(r["id"], r["sentence"])] = (r["verdict"], r.get("why", ""))
sids = sorted({k[0] for k in V if os.path.exists(f"{a.src}/{k[0]}.json")})
for sid in sids:
    RAW[sid] = [l.rstrip() for l in open(f"{a.transcripts}/{sid}.txt", encoding="utf-8") if l.strip()]
    LINES[sid] = [parse_line(l) for l in RAW[sid]]
jobs = [(sid, s, v, w) for (sid, s), (v, w) in V.items() if sid in LINES and v in ("contradicted", "unsupported")]
FIX = dict(zip([(j[0], j[1]) for j in jobs], ThreadPoolExecutor(a.parallel).map(fix, jobs)))
for _, why in FIX.values(): st["fix_" + why] += 1
log = []
for sid in sids:
    d = json.load(open(f"{a.src}/{sid}.json", encoding="utf-8")); secs = []; n = bad = fixed = 0
    for l in d["prose"].splitlines():
        l = l.strip()
        if l.startswith("#"):
            secs.append([l, []]); continue
        if not l or not secs or re.fullmatch(r"[-*]\s*無[。.]?", l):
            continue
        closing = secs[-1][0].lstrip("# ").strip() in ("決定", "待辦")
        bullet = bool(re.match(r"[-*]\s", l)); b = re.sub(r"^[-*]\s*", "", l)
        if re.search(r"\]\s*$", b): b += "。"
        kept = []
        for p in re.split(r"(?<=[。！？])", b):
            p = p.strip()
            if not p: continue
            n += 1; v = V.get((sid, p), ("missing", ""))[0]; new = p if v == "supported" else FIX.get((sid, p), (None, ""))[0]
            if new is None: bad += 1; continue
            if closing and not commitment(new, sid): st["closing_no_commitment"] += 1; continue   # as rd_filter: not counted as a deletion
            if new != p: fixed += 1; log.append({"id": sid, "old": p, "new": new})
            kept.append(new)
        if kept: secs[-1][1].append(("- " if bullet else "") + "".join(kept))
    st["sentences"] += n; st["dropped"] += bad; st["fixed"] += fixed
    if not n or bad / n > a.max_drop:
        st["too_many_bad"] += 1; continue
    out = []
    for h, b in secs:
        closing = h.lstrip("# ").strip() in ("決定", "待辦")
        if b or closing: out.append(h + "\n" + ("\n".join(b) if b else "- 無"))
    if sum(1 for x in out if x.lstrip("# ").split("\n")[0].strip() not in ("決定", "待辦")) < 3:
        st["too_few_topics"] += 1; continue
    d["prose"] = "\n\n".join(out); d["dropped"] = bad; d["fixed"] = fixed; d["sentences"] = n; st["ok"] += 1
    json.dump(d, open(f"{a.dst}/{sid}.json", "w", encoding="utf-8"), ensure_ascii=False)
json.dump(log, open(a.dst.rstrip("/") + ".fixlog.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(dict(st))
