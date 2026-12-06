"""Evaluation gold for the moneyshow held-out episodes: key points from the human-written summary.

The coverage judge (eval/judge_prose.py) reads gold["summary"] as numbered key points and asks whether the
student's minutes convey each one; gold["notes"] feeds decision recall (eval/minutes_report.py), taken from
the teacher traces since the human summaries carry no timestamps per line. One key point per stock or theme
(heading + its 核心觀點 line) and one per market-data bullet; fields the writer marked as not mentioned are dropped.
"""
import argparse
import json
import os
import re

SKIP = "講者未具體提及"


def clean(s: str) -> str:
    s = re.sub(r"\*\*|`", "", s)
    s = re.sub(r"^\s*-\s*", "", s)
    s = re.sub(r"\[\d{1,2}:\d{2}:\d{2}\]\s*", "", s)
    return s.strip()


def key_points(md: str) -> list[str]:
    points, head = [], None
    for line in md.splitlines():
        t = clean(line)
        if not t or SKIP in t:
            continue
        if line.lstrip().startswith("- ") and re.match(r"^\[[^\]]+\]", t):  # stock / ETF heading
            head = t
        elif t.startswith("核心觀點與題材："):
            body = t.split("：", 1)[1].strip()
            points.append(f"{head}：{body}" if head else body)
            head = None
        elif line.lstrip().startswith("- ") and "：" in t and not re.match(r"^(財務/營運數據|操作建議與評價|主持人|.{0,8}：$)", t):
            label, body = t.split("：", 1)
            if body.strip() and len(t) > 15 and not label.endswith(("人", "師", "達人", "王子", "小哥")):
                points.append(t)
    return [f"{i}. {p}" for i, p in enumerate(points, 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="data/split_moneyshow.json")
    ap.add_argument("--targets", default="data/moneyshow/targets")
    ap.add_argument("--teacher", default="runs/teacher/rt-q38-v5-ms")
    ap.add_argument("--out", default="runs/v2/ms-gold")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for sid in json.load(open(a.split))["heldout"]:
        md = open(os.path.join(a.targets, sid + ".md"), encoding="utf-8").read()
        pts = key_points(md)
        notes = json.load(open(os.path.join(a.teacher, sid + ".json"), encoding="utf-8"))["notes"]
        json.dump({"notes": notes, "summary": pts}, open(os.path.join(a.out, sid + ".json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        print(sid, len(pts), "points")


if __name__ == "__main__":
    main()
