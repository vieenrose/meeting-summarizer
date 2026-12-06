"""Programmatic binding check of a cited note against the transcript (no LLM).

Binding errors (a true fact tied to the wrong speaker or the wrong number) are local: the note
cites [ts], so the evidence sits in the transcript lines near ts. For each note:
- every number in the note must occur in the window [ts - BEFORE, ts + AFTER];
- an S label in the note must speak in that window, and the note's numbers should occur in that
  speaker's own lines;
- char 2-gram overlap with the window measures how much of the note is said there at all.
score() returns a risk in [0, 1] (higher = more likely contradicted) and the failed checks.

`--auc` measures it against the judge verdicts of eval/judge_prose_tx.py reports.
"""
import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from summarizer.ingest import parse_line, resolve_citation  # noqa: E402

BEFORE, AFTER = 30, 60
CITE = re.compile(r"[\[［]([\d:,\s]+)[\]］]")
NUM = re.compile(r"(?<![A-Za-z0-9.])\d+(?:\.\d+)?(?![\d.])")
SL = re.compile(r"(?<![A-Za-z0-9])S\d{1,2}(?!\d)")
CJK = re.compile(r"[一-鿿]")


def window(note, lines):
    idx = [i for g in CITE.findall(note) for t in g.split(",") if t.strip()
           for i in [resolve_citation(t.strip(), lines)] if i is not None]
    if not idx:
        return None
    t0, t1 = lines[min(idx)].start_s - BEFORE, lines[max(idx)].start_s + AFTER
    return [l for l in lines if t0 <= l.start_s <= t1]


def score(note, lines):
    win = window(note, lines)
    if win is None:
        return None, ["no_citation"]
    body = CITE.sub("", note)
    text = "".join(l.text for l in win)
    fails, checks = [], 0
    nums = NUM.findall(body)
    win_nums = set(NUM.findall(text))
    for n in nums:
        checks += 1
        if n not in win_nums:
            fails.append(f"num {n} absent")
    for s in set(SL.findall(body)):
        checks += 1
        own = "".join(l.text for l in win if l.speaker == s)
        if not own:
            fails.append(f"{s} silent")
            continue
        for n in nums:
            if n in win_nums and n not in set(NUM.findall(own)):
                checks += 1
                fails.append(f"num {n} not by {s}")
    chars = CJK.findall(SL.sub("", body))
    grams = {a + b for a, b in zip(chars, chars[1:])}
    cover = sum(g in text for g in grams) / len(grams) if grams else 1.0
    risk = 0.6 * (len(fails) / checks if checks else 0.0) + 0.4 * (1 - cover)
    return risk, fails


def auc(pos, neg):
    if not pos or not neg:
        return float("nan")
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    ranks, i = {}, 0
    r = [0.0] * len(allv)
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        for k in range(i, j):
            r[k] = (i + j + 1) / 2
        i = j
    rp = sum(r[k] for k in range(len(allv)) if allv[k][1])
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", default="reports/judge_prose_tx_h38-k2-*.json")
    ap.add_argument("--transcripts", default="data/v2/transcripts")
    a = ap.parse_args()
    cache, pos, neg, uns = {}, [], [], []
    by_fail = {"c": 0, "s": 0}
    for f in sorted(glob.glob(a.reports)):
        for r in json.load(open(f, encoding="utf-8"))["rows"]:
            sid = r["id"]
            if sid not in cache:
                cache[sid] = [parse_line(l) for l in open(os.path.join(a.transcripts, sid + ".txt"),
                                                          encoding="utf-8").read().splitlines() if l.strip()]
            v, fails = score(r["sentence"], cache[sid])
            if v is None:
                continue
            {"contradicted": pos, "supported": neg, "unsupported": uns}.get(r["verdict"], []).append(v)
            if fails and r["verdict"] in ("contradicted", "supported"):
                by_fail[r["verdict"][0]] += 1
    print(f"files {len(glob.glob(a.reports))} contradicted {len(pos)} supported {len(neg)} unsupported {len(uns)}")
    print(f"AUC contradicted vs supported {auc(pos, neg):.3f}; (contr+unsup) vs supported {auc(pos + uns, neg):.3f}")
    print(f"any failed check: contradicted {by_fail['c'] / max(1, len(pos)):.2f}, supported {by_fail['s'] / max(1, len(neg)):.2f}")


if __name__ == "__main__":
    main()
