"""DPO pairs from the student's own reading traces (on-policy), judged note by note.

For every window whose reply holds a note the judge found contradicted (or unsupported), the judge
model rewrites that note from the transcript around its citation, or drops it; each rewrite is then
judged again with eval/judge_prose_tx.py's prompt and kept only if supported. The pair is

    prompt   = what the deployed agent saw for that window (system, compacted journal, window)
    chosen   = the reply with the bad notes replaced by their verified rewrites
    rejected = the reply as the student wrote it

Deletion alone would teach omission (coverage fell to 0.88 with masked SFT), so a pair whose bad
notes were only dropped gets a lower weight. The prompt is rebuilt with the harness's own restart
(the deployed agent restarts before nearly every window at 4k).
"""
import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import eval.realtime_agent as ra  # noqa: E402
from eval.judge_prose_tx import PROMPT as JUDGE, excerpt  # noqa: E402
from summarizer.ingest import parse_line  # noqa: E402
from summarizer.pipeline import ChatClient  # noqa: E402

FIX = """你是嚴格的會議紀錄校對員。以下是會議逐字稿片段（語音辨識結果，可能有錯字、同音字），以及一則根據它寫的筆記。查核員認為這則筆記有誤：{why}

## 逐字稿片段
{excerpt}

## 有誤的筆記
NOTE [{ts}] ({tag}) {text}

依逐字稿改寫這則筆記，只修正錯處（數字、誰主張什麼、建議或決議、保留或通過、對象），保留原本的時間與格式，內容簡短。時間必須是片段中的一行。
若逐字稿無法支持任何類似的筆記，只輸出 DROP。
只輸出一行：NOTE [時間] (類型) 內容，或 DROP。類型為 DECISION、ACTION、NUMBER、OPEN-ISSUE、PROPOSAL 或 -。"""

NOTE_LINE = re.compile(r"^NOTE\s+\[(\d+:\d{2}(?::\d{2})?)\]\s*(?:\(([\w-]+)\)\s*)?(.+)$")


def sentence_of(ts, text):
    return text.rstrip("。") + f" [{ts}]。"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default="runs/student/onp-e4bv8s")
    ap.add_argument("--judged", default="reports/judge_prose_tx_notes-onp-e4bv8s.json")
    ap.add_argument("--transcripts", default="data/v2/transcripts")
    ap.add_argument("--bad", default="contradicted,unsupported")
    ap.add_argument("--window-tokens", type=int, default=1500)
    ap.add_argument("--journal-tokens", type=int, default=1200)
    ap.add_argument("--judge-url", default="http://127.0.0.1:8700/v1")
    ap.add_argument("--judge-model", default="judge")
    ap.add_argument("--parallel", type=int, default=16)
    ap.add_argument("--out", default="data/train/agent_dpo_pairs_onp.jsonl")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    ra.WINDOW_TOKENS = a.window_tokens
    wtok = AutoTokenizer.from_pretrained("Qwen/Qwen3.6-35B-A3B-FP8")
    wcount = lambda t: len(wtok.encode(t, add_special_tokens=False))  # noqa: E731
    chat = ChatClient(a.judge_url, a.judge_model, max_tokens=300)

    verdict = {}
    for r in json.load(open(a.judged, encoding="utf-8"))["rows"]:
        verdict[(r["id"], r["sentence"])] = (r["verdict"], r.get("why", ""))

    jobs, stats = [], {"windows": 0, "bad_windows": 0, "bad_notes": 0, "mismatch": 0}
    for f in sorted(os.listdir(a.traces)):
        if not f.endswith(".json"):
            continue
        sid = f[:-5]
        rec = json.load(open(os.path.join(a.traces, f), encoding="utf-8"))
        lines = [parse_line(l) for l in open(os.path.join(a.transcripts, sid + ".txt"), encoding="utf-8")
                 .read().splitlines() if l.strip()]
        wins = ra.windows_of(lines, wcount)
        replies = {t["window"]: t["reply"] for t in rec["trace"] if "reply" in t and t["window"] != "overview"}
        if len(replies) != len(wins):
            stats["mismatch"] += 1
            continue
        s = ra.Session("http://unused", "x", 0, wcount)
        s.system, s.restart_budget = ra.SYSTEM_V5, a.journal_tokens
        for k, win in enumerate(wins, 1):
            stats["windows"] += 1
            reply = replies[k]
            bad = []
            for i, line in enumerate(reply.splitlines()):
                m = NOTE_LINE.match(line.strip())
                if not m:
                    continue
                v, why = verdict.get((sid, sentence_of(m.group(1), m.group(3).strip())), ("?", ""))
                if v in a.bad.split(","):
                    bad.append({"line": i, "ts": m.group(1), "tag": m.group(2) or "-", "text": m.group(3).strip(),
                                "verdict": v, "why": why})
            if bad:
                journal = [n for n in rec["notes"] if n["window"] < k]
                s.restart(journal)
                block = "\n".join(l.render() for l in win)
                prompt = s.msgs + [{"role": "user", "content": f"## 逐字稿片段 {k}\n{block}"}]
                jobs.append({"session": sid, "window": k, "prompt": prompt, "reply": reply, "bad": bad,
                             "lines": lines})
                stats["bad_windows"] += 1
                stats["bad_notes"] += len(bad)
    print(stats, flush=True)

    def judge(sentence, lines):
        ex = excerpt(sentence, lines)
        if ex is None:
            return "uncited"
        for _ in range(3):
            found = re.findall(r"\{[^{}]*\"verdict\"[^{}]*\}", chat([{"role": "user", "content": JUDGE.format(
                excerpt=ex, sentence=sentence)}]))
            try:
                return json.loads(found[-1])["verdict"]
            except (IndexError, json.JSONDecodeError, KeyError):
                pass
        return "unparsed"

    def fix(b, lines):
        ex = excerpt(sentence_of(b["ts"], b["text"]), lines)
        if ex is None:
            return None
        out = chat([{"role": "user", "content": FIX.format(excerpt=ex, **b)}]).strip().splitlines()
        out = out[-1].strip() if out else ""
        if out == "DROP":
            return "DROP"
        m = NOTE_LINE.match(out)
        if not m or judge(sentence_of(m.group(1), m.group(3).strip()), lines) != "supported":
            return None
        return f"NOTE [{m.group(1)}] ({m.group(2) or '-'}) {m.group(3).strip()}"

    def one(job):
        new = job["reply"].splitlines()
        fixed = dropped = failed = 0
        for b in job["bad"]:
            r = fix(b, job["lines"])
            if r is None:
                failed += 1
                new[b["line"]] = None
            elif r == "DROP":
                dropped += 1
                new[b["line"]] = None
            else:
                fixed += 1
                new[b["line"]] = r
        return {"session": job["session"], "window": job["window"], "prompt": job["prompt"],
                "chosen": "\n".join(x for x in new if x is not None), "rejected": job["reply"],
                "fixed": fixed, "dropped": dropped, "failed": failed,
                "weight": 1.0 if fixed else 0.3}

    rows = list(ThreadPoolExecutor(a.parallel).map(one, jobs))
    with open(a.out, "w", encoding="utf-8") as fo:
        for r in rows:
            if r["chosen"].strip() != r["rejected"].strip():
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    tot = {k: sum(r[k] for r in rows) for k in ("fixed", "dropped", "failed")}
    print({"pairs": sum(r["chosen"].strip() != r["rejected"].strip() for r in rows),
           "with_fix": sum(r["fixed"] > 0 for r in rows), **tot})


if __name__ == "__main__":
    main()
