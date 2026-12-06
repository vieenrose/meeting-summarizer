"""SFT rows for the dense-list conversion from distill/haiku_list_targets.py output, judged against the notes.

One row per segment list (the plain segment_list_prompt -> the kept lines) and one per overview (overview_prompt
over the very sub-list Haiku saw -> the overview). With --judge-url, every list line is judged against its
segment's notes and every overview sentence against the sub-list (eval/judge_prose_notes.py's prompt):
contradicted or unsupported lines are dropped; an overview is dropped if any sentence is contradicted or more than
one is unsupported. Lines with simplified characters are dropped. Held-out sessions are refused.

Rows: {"session", "messages": [user, assistant], "loss_turns": [1]} (no system turn, as the app's conversion calls).
Then --mix: + MS reading rows (MS-dev removed) + a seeded replay sample of the v1 reading rows.
"""
import argparse
import collections
import glob
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from distill.haiku_list_targets import heldout  # noqa: E402
from eval.conversion_prompts import CITE  # noqa: E402
from eval.judge_prose_notes import PROMPT, sentences  # noqa: E402
from eval.realtime_agent import render  # noqa: E402
from eval.summary_metrics import simplified  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", required=True, help="haiku_list_targets.py output dirs")
    ap.add_argument("--out", required=True, help="conversion rows jsonl")
    ap.add_argument("--judge-url")
    ap.add_argument("--judge-model", default="judge")
    ap.add_argument("--parallel", type=int, default=16)
    ap.add_argument("--ms-weight", type=int, default=2, help="repeat moneyshow conversion rows this many times")
    ap.add_argument("--replay", default="data/train/agent_sft_rows_v6.jsonl")
    ap.add_argument("--replay-ratio", type=float, default=1.0, help="replay rows = ratio x conversion rows")
    ap.add_argument("--ms-reading", default="data/train/agent_sft_rows_ms.jsonl")
    ap.add_argument("--mix", help="write the full training mix here")
    ap.add_argument("--ms-reading-weight", type=int, default=1, help="repeat the --ms-reading rows this many times")
    ap.add_argument("--replay-reading-only", action="store_true", help="replay only multi-window reading rows (no title/prose)")
    ap.add_argument("--extra-overviews", default="", help="comma-separated keys of extra overview targets, e.g. overview1000")
    ap.add_argument("--ov-unsupported", type=int, default=1, help="max unsupported sentences tolerated in an overview")
    a = ap.parse_args()
    bad = heldout()
    recs = {}
    for d in a.targets:
        for f in sorted(glob.glob(f"{d}/*.json")):
            sid = os.path.basename(f)[:-5]
            assert sid not in bad, sid
            recs[f"{os.path.basename(d)}__{sid}"] = (sid, json.load(open(f, encoding="utf-8")))
    verdict = {}
    if a.judge_url:
        from summarizer.pipeline import ChatClient
        chat = ChatClient(a.judge_url, a.judge_model, max_tokens=300)
        jobs = []
        for key, (sid, r) in recs.items():
            for si, seg in enumerate(r["segments"]):
                m = re.search(r"的筆記：\n\n(.*?)\n\n列出", seg["prompt"], re.S)
                notes_txt = m.group(1)
                for li, l in enumerate(seg["target"].splitlines()):
                    jobs.append(((key, si, li), l, notes_txt))
            for ok in ["overview"] + [k for k in a.extra_overviews.split(",") if k and k in r]:
                pts = "\n".join(r[ok]["sub"])
                for li, s in enumerate(sentences(r[ok]["target"])):
                    jobs.append(((key, ok, li), s, pts))

        def one(job):
            k, s, notes_txt = job
            for _ in range(3):
                found = re.findall(r"\{[^{}]*\"verdict\"[^{}]*\}",
                                   chat([{"role": "user", "content": PROMPT.format(notes=notes_txt, sentence=s)}]))
                try:
                    v = json.loads(found[-1])["verdict"]
                    if v in ("supported", "contradicted", "unsupported"):
                        return k, v
                except (IndexError, KeyError, json.JSONDecodeError):
                    pass
            return k, "unparsed"
        verdict = dict(ThreadPoolExecutor(a.parallel).map(one, jobs))
        print(f"judged {len(jobs)} units: " + ", ".join(f"{k} {v}" for k, v in collections.Counter(verdict.values()).items()))

    rows, stat = [], collections.Counter()
    for key, (sid, r) in recs.items():
        dom = "ms" if sid.startswith("moneyshow") else "ivod" if sid.startswith("ivod") else "ali"
        for si, seg in enumerate(r["segments"]):
            keep = []
            for li, l in enumerate(seg["target"].splitlines()):
                v = verdict.get((key, si, li), "supported")
                if v != "supported" or simplified(l):
                    stat[f"{dom} line dropped {v if v != 'supported' else 'simp'}"] += 1
                    continue
                keep.append(l)
            if len(keep) >= 2:
                rows.append({"session": sid, "domain": dom, "kind": "list",
                             "messages": [{"role": "user", "content": seg["prompt"]},
                                          {"role": "assistant", "content": "\n".join(keep)}], "loss_turns": [1]})
                stat[f"{dom} list rows"] += 1
        for ok in ["overview"] + [k for k in a.extra_overviews.split(",") if k and k in r]:
            ov = r[ok]["target"]
            vs = [verdict.get((key, ok, li), "supported") for li in range(len(sentences(ov)))]
            if ov and "contradicted" not in vs and vs.count("unsupported") <= a.ov_unsupported and not simplified(ov) \
                    and len(ov) >= 200:
                rows.append({"session": sid, "domain": dom, "kind": ok,
                             "messages": [{"role": "user", "content": r[ok]["prompt"]},
                                          {"role": "assistant", "content": ov}], "loss_turns": [1]})
                stat[f"{dom} {ok} rows"] += 1
            else:
                stat[f"{dom} {ok} dropped"] += 1
    for k in sorted(stat):
        print(f"  {k}: {stat[k]}")
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{a.out}: {len(rows)} conversion rows, {len({r['session'] for r in rows})} sessions")
    if a.mix:
        conv = [r for r in rows for _ in range(a.ms_weight if r["domain"] == "ms" else 1)]
        msr = [json.loads(l) for l in open(a.ms_reading, encoding="utf-8")]
        msr = [r for r in msr if r["session"] not in bad for _ in range(a.ms_reading_weight)]
        assert not {r["session"] for r in msr} & bad
        old = open(a.replay, encoding="utf-8").read().splitlines()
        if a.replay_reading_only:
            old = [l for l in old if len(json.loads(l)["messages"]) > 2]
        rep = random.Random(0).sample(old, min(len(old), int(a.replay_ratio * len(conv))))
        mix = [json.dumps(r, ensure_ascii=False) for r in conv + msr] + rep
        random.Random(1).shuffle(mix)
        open(a.mix, "w", encoding="utf-8").write("\n".join(mix) + "\n")
        kinds = collections.Counter(r["kind"] for r in conv)
        print(f"{a.mix}: {len(conv)} conversion (ms x{a.ms_weight}; {dict(kinds)}) + {len(msr)} ms reading "
              f"(x{a.ms_reading_weight}) + {len(rep)} replay{' (reading only)' if a.replay_reading_only else ''} = {len(mix)}")


if __name__ == "__main__":
    main()
