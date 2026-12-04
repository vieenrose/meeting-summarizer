#!/usr/bin/env python3
"""v5 step 3 (2026-11-13, user): global title for a part-by-part summary, written after the last part.

v5_title.py RUN_DIR URL [MODEL]
For each merged summary RUN_DIR/{sid}.json ({"prose": ...}), the model sees only the section titles with the first
sentence of each section (no transcript) and writes one title (grammar: 4-30 chars, one line). Adds "title" to the json
and prints a check line: length, share of title characters that appear in the section titles (grounding).
"""
import glob, json, re, sys, urllib.request

RUN, URL = sys.argv[1], sys.argv[2].rstrip("/"); MODEL = sys.argv[3] if len(sys.argv) > 3 else "bolt"
import os
GRAMMAR = 'root ::= [^\\n#\\[\\]「」"]{4,36}'   # 2026-11-13 v2: room above the 20-char target so the title ends by itself
MODE = os.environ.get("TITLE_INPUT", "first")   # first: section titles + first sentence; titles: section titles only
KEY = os.environ.get("TITLE_KEY", "title")
PROMPT = ("以下是一場會議摘要各段的{what}。請為整場會議寫一個總標題：點出一個主軸，最多再帶兩個子題，不要逐項列舉；"
          "涵蓋全場，不偏重開頭；只用下列內容中出現的資訊，不提具體個股或人名；約 20 字，不超過 30 字，只輸出標題本身。\n\n{outline}")


def outline(prose):
    out = []
    for m in re.finditer(r"^##\s*(.+)\n+([^\n]*)", prose, re.M):
        t = m.group(1).strip()
        if t.startswith(("決定", "待辦")): continue
        first = re.sub(r"\[[\d:]+\]", "", m.group(2)).split("。")[0].strip()
        out.append(f"- {t}：{first}" if MODE == "first" else f"- {t}")
    return "\n".join(out)


def ask(text):
    body = {"model": MODEL, "messages": [{"role": "user", "content": PROMPT.format(outline=text, what="標題與首句" if MODE == "first" else "標題")}],
            "max_tokens": 64, "temperature": 0, "grammar": GRAMMAR}
    req = urllib.request.Request(URL + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]["message"]["content"].strip()


for f in sorted(glob.glob(f"{RUN}/*.json")):
    d = json.load(open(f, encoding="utf-8")); o = outline(d.get("prose", ""))
    if not o: print(f, "no sections"); continue
    t = ask(o); src = set("".join(re.findall(r"^##\s*(.+)$", d["prose"], re.M)))
    g = sum(c in src for c in t) / max(1, len(t))
    d[KEY] = t; json.dump(d, open(f, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{f.rsplit('/', 1)[-1]}\t{len(t)}\tground {g:.2f}\tlist {t.count('、')}\t{t}", flush=True)
