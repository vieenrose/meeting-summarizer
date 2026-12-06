"""Restore the protected words of IVOD transcripts from the raw ASR chunks (.chunks.json): s2twp rewrote 程序→程式, 支持→支援,
文件→檔案, 项目→專案, 对象→物件. The original chunk parser is gone, so per converted form the i-th occurrence in the converted raw text
is mapped to the i-th occurrence in the .txt, only when both counts match; otherwise that form stays as it is in that session
(reported). Only those words change: no ASR correction, same lines and timestamps.
Usage: rebuild_ivod_protected.py SRC_DIR OUT_DIR"""
import glob, json, os, re, sys
import opencc
PROTECT = re.compile(r"(?<!小)(程序|支持|文件|项目|对象)(?!员)")
FORMS = {"程式": "程序", "支援": "支持", "檔案": "文件", "專案": "項目", "物件": "對象"}
full = opencc.OpenCC("s2twp").convert
src, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
tot = dict(sessions=0, forms_ok=0, forms_count_mismatch=0, words_fixed=0, words_left=0, lines=0, lines_changed=0)
for p in sorted(glob.glob(f"{src}/*.chunks.json")):
    sid = os.path.basename(p)[:-len(".chunks.json")]
    raw = "".join(map(str, json.load(open(p, encoding="utf-8"))["chunks"]))
    cur = open(f"{src}/{sid}.txt", encoding="utf-8").read(); txt = list(cur)
    parts = PROTECT.split(raw); conv = ""; flag = {}
    for i, q in enumerate(parts):
        c = full(q)
        if i % 2 and c in FORMS:
            flag[len(conv)] = True
        conv += c
    for form, back in FORMS.items():
        a = [m.start() for m in re.finditer(form, conv)]; b = [m.start() for m in re.finditer(form, cur)]
        want = [i for i, x in enumerate(a) if x in flag]
        if len(a) != len(b):
            tot["forms_count_mismatch"] += 1; tot["words_left"] += len(want); continue
        tot["forms_ok"] += 1; tot["words_fixed"] += len(want)
        for i in want:
            txt[b[i]:b[i] + 2] = list(back)
    new = "".join(txt)
    open(f"{out}/{sid}.txt", "w", encoding="utf-8").write(new)
    a, b = cur.splitlines(), new.splitlines(); assert len(a) == len(b)
    tot["sessions"] += 1; tot["lines"] += len(a); tot["lines_changed"] += sum(x != y for x, y in zip(a, b))
print(tot)
