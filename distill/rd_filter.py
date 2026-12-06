"""2026-11-09 Delete (never rewrite) the sentences of sectioned targets that the judge flags contradicted/unsupported.
A topic left empty is removed; an emptied 決定/待辦 becomes '- 無'. Input: DIR of sectioned JSONs (key prose), verdict report of
their flattened copy (eval/flatten_sections.py + judge_prose_tx). Sessions losing > --max-drop of their sentences are skipped.
Usage: rd_filter.py SRC VERDICTS.json DST [--max-drop 0.3]"""
import argparse, json, os, re, requests
from collections import Counter
ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("verdicts"); ap.add_argument("dst"); ap.add_argument("--max-drop", type=float, default=0.3)
ap.add_argument("--transcripts", help="also check 決定/待辦 items against the transcript with q38"); ap.add_argument("--url", default="http://127.0.0.1:8791/v1"); ap.add_argument("--model", default="q38")
AN = re.compile(r"\[(\d+(?::\d+)+)\]")
sec = lambda t: sum(int(x) * 60 ** i for i, x in enumerate(reversed(t.split(":"))))
Q = """會議逐字稿片段：
{w}

摘要條目：{s}
這個條目在片段中是否對應會議明確作出的決定、通過事項，或有人承諾/被指派要做的事？單純的建議、意見、討論、質詢或個人看法都算否。只回答「是」或「否」。"""


def commitment(item, sid):
    """Review B3: flatten_sections hides the headers from the judges, so ask q38 about each closing item against the transcript around its anchor."""
    m = AN.search(item)
    if not m: return False
    t = sec(m.group(1)); w = []
    for l in open(f"{a.transcripts}/{sid}.txt", encoding="utf-8"):
        c = AN.match(l)
        if c and abs(sec(c.group(1)) - t) <= 90: w.append(l.rstrip())
    r = requests.post(a.url + "/chat/completions", json={"model": a.model, "messages": [{"role": "user", "content": Q.format(w="\n".join(w), s=AN.sub("", item))}], "temperature": 0, "max_tokens": 8, "chat_template_kwargs": {"enable_thinking": False}}, timeout=600).json()
    return r["choices"][0]["message"]["content"].strip().startswith("是")


a = ap.parse_args(); os.makedirs(a.dst, exist_ok=True); V = {}; st = Counter()
for r in json.load(open(a.verdicts))["rows"]:
    V[(r["id"], r["sentence"])] = r["verdict"]
for sid in sorted({k[0] for k in V}):
    d = json.load(open(f"{a.src}/{sid}.json", encoding="utf-8")); secs = []; n = bad = 0
    for l in d["prose"].splitlines():
        l = l.strip()
        if l.startswith("#"):
            secs.append([l, []]); continue
        if not l or not secs or re.fullmatch(r"[-*]\s*無[。.]?", l):
            continue
        closing = secs[-1][0].lstrip("# ").strip() in ("決定", "待辦")
        bullet = bool(re.match(r"[-*]\s", l)); body = re.sub(r"^[-*]\s*", "", l)
        if re.search(r"\]\s*$", body): body += "。"
        kept = []
        for p in re.split(r"(?<=[。！？])", body):
            if not p.strip(): continue
            n += 1
            v = V.get((sid, p.strip()), "missing")   # fail closed: unjudged text is not kept in a training target
            st[f"v_{v}"] += 1
            if closing and v == "supported" and a.transcripts and not commitment(p, sid):
                st["closing_no_commitment"] += 1
            elif v != "supported": bad += 1
            else: kept.append(p.strip())
        if kept: secs[-1][1].append(("- " if bullet else "") + "".join(kept))
    if not n or bad / n > a.max_drop:
        st["too_many_bad"] += 1; continue
    out = []
    for h, b in secs:
        closing = h.lstrip("# ").strip() in ("決定", "待辦")
        if b or closing: out.append(h + "\n" + ("\n".join(b) if b else "- 無"))
    if sum(1 for x in out if x.lstrip("# ").split("\n")[0].strip() not in ("決定", "待辦")) < 3:
        st["too_few_topics"] += 1; continue
    d["prose"] = "\n\n".join(out); d["dropped"] = bad; d["sentences"] = n; st["ok"] += 1; st["sentences"] += n; st["dropped"] += bad
    json.dump(d, open(f"{a.dst}/{sid}.json", "w", encoding="utf-8"), ensure_ascii=False)
print(dict(st))
