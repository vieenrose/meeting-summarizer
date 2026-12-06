"""2026-11-07 Pilot rows -> rows without S1/S2 subjects (the student copied them and mis-attributed). Usage: relabel_balanced_rows.py IN OUT [--every K]"""
import json, re, sys
OLD = "- 只有逐字稿中明確說出的講者、部門或職稱才可作為主詞；不確定是誰說的，就不寫主詞。\n"
NEW = "- 不要寫 S1、S2 這類講者代號，直接陳述內容；只有逐字稿中明確說出姓名、部門或職稱時才可作為主詞。\n"
PRE = re.compile(r"^S\d+\s*(?:也|則|並|再|又)?\s*(?:明確|進一步)?(?:表示|指出|認為|提出|提到|說明|提醒|建議|強調|稱|說|詢問|問)?\s*[，,：:]?\s*")
every = int(sys.argv[sys.argv.index("--every") + 1]) if "--every" in sys.argv else 1
n = kept = left = 0
with open(sys.argv[2], "w", encoding="utf-8") as o:
    for l in open(sys.argv[1], encoding="utf-8"):
        r = json.loads(l); u, a = r["messages"]
        assert OLD in u["content"]
        u["content"] = u["content"].replace(OLD, NEW, 1)
        out = []
        for s in a["content"].splitlines():
            s = PRE.sub("", s); n += 1
            if re.search(r"\bS\d+\b", s):
                left += 1; continue
            out.append(s)
        out = out[::every]; kept += len(out); a["content"] = "\n".join(out)
        o.write(json.dumps(r, ensure_ascii=False) + "\n")
print("sentences", n, "still labelled, dropped", left, "kept", kept)
