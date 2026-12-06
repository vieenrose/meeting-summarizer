"""Which moneyshow gold key points can a summarizer recover from the ASR transcript at all?

The moneyshow gold points come from the human-written show summaries (distill/ms_gold.py), not from the transcript,
and the ASR is taken as is (no correction): a stock it mishears beyond recognition, or a fact only the written
summary carries, is out of reach for every model. The judge reads the transcript (in two halves, to fit its context)
and labels each point:

  intro        a guest or host introduction (name + title), which a meeting summary does not carry
  stated       the transcript conveys the point's core content (a homophone or near-miss name for the stock counts)
  absent       it does not

Writes <out>/<sid>.json = gold + "recoverable": [1-based point numbers labelled stated]. --rescore then recomputes
coverage on the recoverable points from existing judge_prose reports (their per-session "covered" lists), so no
candidate is re-judged.
"""
import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from summarizer.pipeline import ChatClient  # noqa: E402

PROMPT = """以下是一段財經節目的語音辨識逐字稿（含辨識錯誤，例如股票名稱常被寫成同音字），以及一份人工撰寫的節目重點清單。

## 逐字稿（第 {part} 部分，共 2 部分）
{tx}

## 重點清單
{points}

請逐項判斷每一個重點：
- "intro"：只是來賓或主持人的介紹（姓名、頭銜、專長）。
- "stated"：這部分逐字稿有講到該重點的核心內容（股票名稱寫成同音字或近似字也算）。
- "absent"：這部分逐字稿沒有講到。

只輸出 JSON：{{"labels": {{"1": "stated", "2": "absent", ...}}}}"""


def parse(reply):
    m = re.search(r"\{.*\}", reply, re.S)
    try:
        return json.loads(m.group(0)).get("labels", {}) if m else {}
    except json.JSONDecodeError:
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="runs/v2/ms-gold")
    ap.add_argument("--transcripts", default="data/moneyshow/transcripts")
    ap.add_argument("--split", default="data/split_moneyshow.json")
    ap.add_argument("--out", default="runs/v2/ms-gold-rec")
    ap.add_argument("--judge-url")
    ap.add_argument("--judge-model", default="judge")
    ap.add_argument("--locate", type=int, default=0, help="with --judge-url: also locate each point in K equal parts "
                    "of the transcript (writes 'part': 1..K or 0, used by eval/summary_metrics.py's worst-segment recall)")
    ap.add_argument("--rescore", nargs="*", default=[], help="judge_prose report JSONs to rescore on recoverable points")
    a = ap.parse_args()
    sessions = json.load(open(a.split))["heldout"]
    if a.judge_url and a.locate:
        chat = ChatClient(a.judge_url, a.judge_model, max_tokens=1500)
        loc = PROMPT.replace("（第 {part} 部分，共 2 部分）", "（第 {part} 部分，共 %d 部分）" % a.locate)

        def place(sid):
            path = f"{a.out}/{sid}.json"
            gold = json.load(open(path, encoding="utf-8"))
            lines = open(f"{a.transcripts}/{sid}.txt", encoding="utf-8").read().splitlines()
            n, k = len(gold["summary"]), a.locate
            part = [0] * n
            for j in range(k):
                tx = "\n".join(lines[max(0, j * len(lines) // k - 5):(j + 1) * len(lines) // k + 5])
                for _ in range(3):
                    v = parse(chat([{"role": "user", "content": loc.format(part=j + 1, tx=tx, points="\n".join(gold["summary"]))}]))
                    if v:
                        break
                for i, lab in v.items():
                    if str(i).isdigit() and 1 <= int(i) <= n and lab == "stated" and not part[int(i) - 1]:
                        part[int(i) - 1] = j + 1
            gold["part"], gold["parts"] = part, k
            json.dump(gold, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            return part

        located = list(ThreadPoolExecutor(4).map(place, sessions))
        print(f"located: {sum(x > 0 for p in located for x in p)}/{sum(map(len, located))} points in {a.locate} parts")
    elif a.judge_url:
        os.makedirs(a.out, exist_ok=True)
        chat = ChatClient(a.judge_url, a.judge_model, max_tokens=1500)

        def one(sid):
            gold = json.load(open(f"{a.gold}/{sid}.json", encoding="utf-8"))
            lines = open(f"{a.transcripts}/{sid}.txt", encoding="utf-8").read().splitlines()
            half = len(lines) // 2
            parts = ["\n".join(lines[:half + 5]), "\n".join(lines[half - 5:])]   # small overlap at the cut
            points = "\n".join(gold["summary"])
            n = len(gold["summary"])
            label = {i: "absent" for i in range(1, n + 1)}
            for k, tx in enumerate(parts, 1):
                for _ in range(3):
                    v = parse(chat([{"role": "user", "content": PROMPT.format(part=k, tx=tx, points=points)}]))
                    if v:
                        break
                for i, lab in v.items():
                    if str(i).isdigit() and 1 <= int(i) <= n:
                        i = int(i)
                        if lab == "intro" or (lab == "stated" and label[i] != "intro"):
                            label[i] = lab
            gold["labels"] = [label[i] for i in range(1, n + 1)]
            gold["recoverable"] = [i for i in range(1, n + 1) if label[i] == "stated"]
            json.dump(gold, open(f"{a.out}/{sid}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            return label

        tot = {"intro": 0, "stated": 0, "absent": 0}
        for lab in ThreadPoolExecutor(4).map(one, sessions):
            for x in lab.values():
                tot[x] += 1
        print(f"gold points: {sum(tot.values())}, " + ", ".join(f"{k} {v / sum(tot.values()):.0%}" for k, v in tot.items()))
    for rep in a.rescore:
        r = json.load(open(rep, encoding="utf-8"))
        covs, raw = [], []
        for row in r["rows"]:
            rec = set(json.load(open(f"{a.out}/{row['id']}.json", encoding="utf-8"))["recoverable"])
            if rec:
                covs.append(len(rec & set(row.get("covered", []))) / len(rec))
            raw.append(row["coverage"])
        print(f"{r['candidate']}: n={len(raw)} coverage all points {sum(raw) / len(raw):.2f}, "
              f"recoverable points {sum(covs) / max(1, len(covs)):.2f}")


if __name__ == "__main__":
    main()
