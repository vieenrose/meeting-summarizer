"""Title and prose targets for the style-conversion turns, written by a model from journals.

For each journal (the teacher's v5 journals, and the student's own, so the student learns to
convert the kind of notes it actually writes), the model is given VoxSumDroid's two calls exactly
(eval/conversion_prompts.py). The same script produces a student's outputs for evaluation, by
pointing --url at the student instead of the teacher.

Output: one JSON per session with notes, title_raw, prose_raw (judged by eval/judge_prose_notes.py
before becoming training rows in distill/build_convert_sft.py).
"""
import argparse
import collections
import glob
import json
import math
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from eval.conversion_prompts import PROSE_MAX, TITLE_MAX, _sec, compact_notes, prose_budget, prose_prompt, merge_prose_prompt, segment_notes, list_cap, segment_list_prompt, overview_prompt, CITE, segment_points_prompt, segment_prose_prompt, title_prompt, trim_to_sentence  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--journals", nargs="+", required=True, help="run dirs whose JSONs carry 'notes'")
    ap.add_argument("--only", help="split JSON with a 'heldout' list: restrict to these sessions")
    ap.add_argument("--urls", required=True, help="comma-separated OpenAI-compatible base URLs")
    ap.add_argument("--model", default="q38")
    ap.add_argument("--out", required=True)
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--max-journal-chars", type=int, default=0,
                    help="compact each journal to this many characters first (a 4k-context runtime)")
    ap.add_argument("--spread", type=int, default=0, help="compact_notes spread: budget split over k parts of the timeline")
    ap.add_argument("--scaled-prose", action="store_true", help="long-meeting variant: prose length grows with the meeting")
    ap.add_argument("--segment-min", type=int, default=0, help="segmented prose: one paragraph per M minutes of meeting")
    ap.add_argument("--seg-total", type=int, default=0, help="with --segment-min: fixed total length, split over the segments")
    ap.add_argument("--two-stage", type=int, default=0, help="with --segment-min: key points per segment, then one prose "
                    "of about this many characters from all of them")
    ap.add_argument("--dense-list", type=int, default=0, help="with --segment-min: dense key-point list per segment "
                    "(assembled in code) plus one overview of about this many characters from at most 25 of the points")
    ap.add_argument("--list-cap", type=int, default=12, help="dense list: max key points per segment (deployed 12)")
    ap.add_argument("--list-frac", type=float, default=2 / 3, help="dense list: key points per segment = frac x notes (deployed 2/3)")
    ap.add_argument("--no-overview", action="store_true", help="dense list: skip the overview call (list only)")
    ap.add_argument("--guide", help="dir of <sid>.md human summaries: the prose request also lists their key points "
                    "as priorities (the training row keeps the plain request, so the student learns to select them)")
    a = ap.parse_args()
    keep = set(json.load(open(a.only))["heldout"]) if a.only else None
    os.makedirs(a.out, exist_ok=True)
    jobs = []
    for d in a.journals:
        for f in sorted(glob.glob(f"{d}/*.json")):
            sid = os.path.basename(f)[:-5]
            if keep is not None and sid not in keep:
                continue
            rec = json.load(open(f, encoding="utf-8"))
            notes = rec.get("notes") or []
            if notes and a.max_journal_chars and not a.segment_min:
                notes = compact_notes(notes, a.max_journal_chars, a.spread)
            if notes:
                jobs.append((f"{os.path.basename(d)}__{sid}" if len(a.journals) > 1 else sid, notes,
                             (rec.get("timing") or {}).get("meeting_s", 0)))
    urls = a.urls.split(",")

    use = collections.defaultdict(lambda: [0, 0, 0])

    def gen(i, content, max_tokens):
        r = requests.post(urls[i % len(urls)].rstrip("/") + "/chat/completions", timeout=900, json={
            "model": a.model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": 0.2, "chat_template_kwargs": {"enable_thinking": False}}).json()
        u = r.get("usage") or {}                    # per-session conversion cost (efficiency metrics)
        use[i][0] += u.get("prompt_tokens", 0); use[i][1] += u.get("completion_tokens", 0); use[i][2] += 1
        return re.sub(r"<think>.*?</think>", "", r["choices"][0]["message"]["content"] or "", flags=re.S).strip()

    def one(ij):
        i, (key, notes, meeting_s) = ij
        p = os.path.join(a.out, key + ".json")
        if os.path.exists(p):
            return
        prose_max, chars = prose_budget(meeting_s) if a.scaled_prose else (PROSE_MAX, None)
        ask = prose_prompt(notes, chars)
        if a.guide:
            from distill.ms_gold import key_points
            md = os.path.join(a.guide, key.split("__")[-1] + ".md")
            if os.path.exists(md):
                ask += ("\n\n參考：一位編輯為這場會議寫的重點如下。筆記裡有提到的重點優先寫進摘要；"
                        "筆記裡沒有的內容一律不要寫。\n" + "\n".join(key_points(open(md, encoding="utf-8").read())))
        try:
            if a.segment_min:
                segs = segment_notes(notes, meeting_s, a.segment_min)
                fit = lambda p: compact_notes(p, a.max_journal_chars) if a.max_journal_chars else p
                if a.dense_list:
                    seglists = []
                    for sp, j, k, span in segs:
                        fp = fit(sp)
                        cap = list_cap(fp, a.list_cap, a.list_frac)
                        lines = [re.sub(r"^[-*•\d.、\s]+(?=\[)", "", l.strip())
                                 for l in gen(i, segment_list_prompt(fp, j, k, span, cap), max(380, 32 * cap + 60)).splitlines()]
                        seglists.append([l for l in lines if CITE.match(l)][:cap])
                    points = [l for sl in seglists for l in sl]
                    sub = points if len(points) <= 25 else [points[round(t * (len(points) - 1) / 24)] for t in range(25)]
                    overview = "" if a.no_overview else trim_to_sentence(gen(i, overview_prompt(sub, a.dense_list), int(a.dense_list * 1.3)))
                    paras = ([overview] if overview else []) + ["重點清單\n" + "\n".join(points)]
                elif a.two_stage:
                    points = [l.strip() for p, j, k, span in segs
                              for l in gen(i, segment_points_prompt(fit(p), j, k, span), 200).splitlines()
                              if l.strip() and l.strip() not in ("<turn|>",)]
                    paras = [trim_to_sentence(gen(i, merge_prose_prompt(points, a.two_stage), int(a.two_stage * 1.2)))]
                else:
                    c = max(40, a.seg_total // len(segs)) if a.seg_total else 150
                    paras = [trim_to_sentence(gen(i, segment_prose_prompt(fit(p), j, k, span, c), max(80, 2 * c)))
                             for p, j, k, span in segs]
                title_notes = compact_notes(notes, a.max_journal_chars, 4) if a.max_journal_chars else notes
                rec = {"notes": notes, "title_raw": gen(i, title_prompt(title_notes), TITLE_MAX),
                       "prose_raw": "\n\n".join(paras), "prose_max": 300 * len(paras), "points": points if a.two_stage or a.dense_list else None,
                       **({"overview": overview, "seglists": seglists} if a.dense_list else {})}
            else:
                rec = {"notes": notes, "title_raw": gen(i, title_prompt(notes), TITLE_MAX),
                       "prose_raw": gen(i, ask, prose_max), "prose_max": prose_max}
        except Exception as e:                      # e.g. a journal longer than a server slot
            print(f"skip {key}: {str(e)[:120]}", flush=True)
            skipped.append(key)
            return
        rec["usage"] = dict(zip(("prompt_tokens", "completion_tokens", "calls"), use[i]))
        json.dump(rec, open(p, "w", encoding="utf-8"), ensure_ascii=False)

    skipped = []
    list(ThreadPoolExecutor(a.parallel).map(one, enumerate(jobs)))
    print(f"{len(jobs)} journals -> {a.out}")
    if skipped:   # silently missing sessions made earlier prose numbers look better than they were
        print(f"WARNING: {len(skipped)} of {len(jobs)} journals SKIPPED (not in the results): {', '.join(sorted(skipped))}", flush=True)
        sys.exit(2)


if __name__ == "__main__":
    main()
