#!/usr/bin/env python3
"""2026-11-16 ITN regression on real summaries: new summarizer/zh_itn.py against a previous copy.
usage: itn_regress.py OLD_zh_itn.py [RUN_GLOB ...]   (python of $CLAUDE_JOB_DIR/tmp/itnenv; WeTextProcessing + cn2an)
Prints the lines changed, every old/new difference (minimal window) and the suspicious outputs: a Latin letter or symbol the
source does not have, a date where the source has no 月, a digit glued to a Chinese numeral."""
import sys, json, glob, re, importlib.util, collections
def load(p, name):
    sp = importlib.util.spec_from_file_location(name, p); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
new = load("summarizer/zh_itn.py", "n"); old = load(sys.argv[1], "o")
G = sys.argv[2:] or ["runs/student/ps3nc-n32k-*-s[1-4]/*.json", "runs/student/ps3ncL-n32k-*-s[1-2]/*.json", "runs/student/pbq-n32k-*-s1/*.json"]
text = lambda o: o.get("prose") or o.get("display") or o.get("raw") or ""
def win(x, y):
    i = 0
    while i < min(len(x), len(y)) and x[i] == y[i]: i += 1
    j = 0
    while j < min(len(x), len(y)) - i and x[-1 - j] == y[-1 - j]: j += 1
    return x[max(0, i - 8):len(x) - j + 6], y[max(0, i - 8):len(y) - j + 6]
n = ch = 0; seen = collections.Counter(); susp = []
for f in sorted(f for g in G for f in glob.glob(g)):
    for line in text(json.load(open(f))).split("\n"):
        if not line.strip(): continue
        n += 1; a = new.itn(line); b = old.itn(line); ch += a != line
        if a != b: seen[win(b, a)] += 1
        if set(re.findall(r"[A-Za-z°$¥²³‰/]", a)) - set(line) or (re.search(r"[0-9]月[0-9]+日", a) and "月" not in line) or \
           (re.search(r"[0-9][零一二三四五六七八九十百千][^萬億多幾]", a) and not re.search(r"[0-9][零一二三四五六七八九十百千]", line)):
            susp.append(win(line, a))
print("lines", n, "changed by the new ITN", ch, "| new != old", sum(seen.values()), "| suspicious", len(susp))
for (wb, wa), c in seen.most_common(80): print(c, "old:", wb, "| new:", wa)
for wl, wa in susp[:40]: print("SUSPICIOUS", wl, "=>", wa)
