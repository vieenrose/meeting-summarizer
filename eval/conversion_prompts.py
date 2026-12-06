"""The two conversion calls VoxSumDroid makes at the end of a meeting, reproduced exactly
(core/reader/ReaderLane.title / .prose, v0.45.1): the whole journal, rendered as
ReaderProtocol.render writes it, in one user turn with no system turn; generation stops at <turn|>.

These are style conversions, not syntheses: the output must say nothing the notes do not say.
distill/convert_targets.py distills them from the teacher; eval/judge_prose_notes.py checks the
prose against the notes it was written from.
"""
import math
import re

from eval.realtime_agent import render

TITLE_MAX, PROSE_MAX = 48, 600


def title_prompt(notes):
    return "以下是一場會議的筆記：\n\n" + "\n".join(map(render, notes)) + "\n\n為這場會議寫一個標題，不超過 20 個字。只輸出標題。"


def prose_prompt(notes, chars=None):
    """chars: the long-meeting variant (proposed, not yet in the app) -- a length target, and every part of the
    meeting covered in order, so the reply ends before the token cap instead of losing the meeting's second half."""
    ask = ("以下是一場會議的筆記：\n\n" + "\n".join(map(render, notes)) +
           "\n\n根據這些筆記，用連貫的段落寫一份會議摘要（不要條列、不要標題），"
           "說明討論了什麼、決定了什麼、誰要做什麼、還有什麼沒解決。"
           "只寫筆記裡有的內容；提到某件事時在句尾附上筆記的時間，例如 [1:23]。")
    if chars:
        ask += f"全文約 {chars} 字，依時間順序涵蓋會議的前段、中段和後段，每段篇幅相近，不要只寫開頭。"
    return ask


def segment_prose_prompt(notes, part, parts, span, chars=150):
    """Segmented variant (proposed, not yet in the app): one short paragraph per time segment of the meeting, so a long
    or dense meeting is covered end to end -- a single request writes ~450 characters whatever the target, all about
    the first hour."""
    return ("以下是一場會議其中一段（第 %d/%d 段，%s）的筆記：\n\n" % (part, parts, span) + "\n".join(map(render, notes)) +
            f"\n\n根據這些筆記，用一段連貫的文字（不要條列、不要標題，約 {chars} 字）寫這一段的重點："
            "討論了什麼、決定了什麼、誰要做什麼。只寫筆記裡有的內容；句尾附上筆記的時間，例如 [1:23]。")


def segment_points_prompt(notes, part, parts, span, m=3):
    """Two-stage prose, stage 1 (proposed): the few key points of one time segment, one short line each."""
    return ("以下是一場會議其中一段（第 %d/%d 段，%s）的筆記：\n\n" % (part, parts, span) + "\n".join(map(render, notes)) +
            f"\n\n從這些筆記中挑出這一段最重要的重點，最多 {m} 點，每點一行、不超過 30 字，行尾附上筆記的時間，例如 [1:23]。"
            "優先挑決定、待辦和具體的數字或對象。只寫筆記裡有的內容，只輸出重點。")


def list_cap(notes, mx=12, frac=2 / 3):
    """Dense list: how many key points a segment may yield, scaled by its note count (3 to mx; deployed 12, 2/3).
    Round-2 finding (2026-10-14): E4B RC writes ~84 notes/h, so 12 x 3 segments kept 34 points of 84 -- the cap,
    not the model, was the recall ceiling of the dense list; mx / frac are swept by distill/convert_targets.py."""
    return min(mx, max(3, int(len(notes) * frac)))


def segment_list_prompt(notes, part, parts, span, m):
    """Dense list, stage 1 (one call per segment, run at the segment's end): the segment's key facts, one per line,
    each opening with its note's time. The 重點清單 is these lines concatenated in code (no merge call)."""
    return ("以下是一場會議其中一段（第 %d/%d 段，%s）的筆記：\n\n" % (part, parts, span) + "\n".join(map(render, notes)) +
            f"\n\n列出這一段的重點，最多 {m} 點。每點一行、不超過 40 字，開頭寫筆記的時間，例如：[1:23] 誰：內容。"
            "每點只寫一件事，保留具體的數字、名稱、對象和誰說的；優先寫決定、待辦、數字。"
            "只寫筆記裡有的內容，不要重複，只輸出清單。")


def overview_prompt(points, chars):
    """Dense list, final call: a short overview paragraph from a capped, time-spread subset of the list."""
    return ("以下是一場會議依時間順序整理的重點：\n\n" + "\n".join(points) +
            f"\n\n根據這些重點，用一段連貫的文字寫約 {chars} 字的會議總覽（不要條列、不要標題），"
            "說明會議談了哪些主題、得出什麼結論，前段、中段、後段都要寫到。"
            "只寫重點裡有的內容；句尾附上時間，例如 [1:23]。")


def merge_prose_prompt(points, chars):
    """Two-stage prose, stage 2 (proposed): a fixed-length prose from the key points of every segment, so a long or
    dense meeting is covered end to end without the prose growing with the meeting."""
    return ("以下是一場會議依時間順序整理的重點：\n\n" + "\n".join(points) +
            f"\n\n根據這些重點，用連貫的段落寫一份約 {chars} 字的會議摘要（不要條列、不要標題），"
            "會議的前段、中段、後段都要寫到；相關的重點合併成一句，例如同一類的多個對象寫在同一句。"
            "只寫重點裡有的內容；句尾附上時間，例如 [1:23]。")


def segment_notes(notes, meeting_s, minutes=20):
    """Segmented prose: the notes cut into ceil(duration / minutes) equal time segments -> [(notes, part, parts, span)]
    for segment_prose_prompt, empty segments left out. One paragraph per segment, joined with a blank line."""
    end = max([meeting_s] + [_sec(n["ts"]) + 1 for n in notes])
    k = max(1, math.ceil(end / (60 * minutes)))
    fmt = lambda s: f"{int(s // 3600)}:{int(s % 3600 // 60):02d}:00"
    parts = [[n for n in notes if min(k - 1, int(k * _sec(n["ts"]) / end)) == j] for j in range(k)]
    return [(p, j + 1, k, f"{fmt(end * j / k)}-{fmt(end * (j + 1) / k)}") for j, p in enumerate(parts) if p]


def prose_budget(meeting_s):
    """Long-meeting variant: (max_tokens, target characters) growing with the meeting's length -- 600 tokens up to
    1 h, +300 per further hour, at most 1400 (a compacted 3900-character journal is ~2.4k tokens of a 4k context)."""
    tokens = int(min(1400, max(600, 300 + 300 * meeting_s / 3600)))
    return tokens, int(tokens * 0.9)            # ~1.1 zh-TW characters per token in the K2 / Gemma vocabularies


def trim_to_sentence(text):
    """A reply cut by the token cap ends mid-sentence: drop the unfinished tail (keeps everything up to the last 。！？)."""
    m = list(re.finditer(r"[。！？](\s*\[[^\]]*\])?", text))
    return text[:m[-1].end()] if m else text


CITE = re.compile(r"\[(\d+:\d{2}(?::\d{2})?)\]")


def clean_title(raw):
    """ReaderLane.title's sanitising: first non-blank line, stripped, at most 40 characters."""
    line = next((l for l in raw.split("<turn|>")[0].splitlines() if l.strip()), "")
    return line.strip().strip("「」\"*# ")[:40]


def clean_prose(raw, notes):
    """ReaderLane.prose's sanitising: citations not in the journal are removed, bullet and header
    lines dropped, paragraphs joined by a blank line."""
    known = {n["ts"] for n in notes}
    text = CITE.sub(lambda m: m.group(0) if m.group(1) in known else "", raw.split("<turn|>")[0])
    lines = [l.strip().lstrip("#").strip() for l in text.splitlines()]
    return "\n\n".join(l for l in lines if l and not l.startswith(("-", "*")))


def form(raw, notes):
    """How well a raw prose reply keeps the requested form, before any sanitising."""
    known = {n["ts"] for n in notes}
    body = raw.split("<turn|>")[0]
    lines = [l.strip() for l in body.splitlines() if l.strip()]
    cites = CITE.findall(body)
    sents = [s for s in re.split(r"(?<=[。！？])", body.replace("\n", "")) if len(s.strip()) >= 6]
    return {"bullets": sum(l.startswith(("-", "*", "•")) or bool(re.match(r"^\d+[.、]", l)) for l in lines),
            "headers": sum(l.startswith("#") or (l.startswith("**") and l.endswith("**")) for l in lines),
            "citations": len(cites), "bad_citations": sum(c not in known for c in cites),
            "sentences": len(sents), "cited_sentences": sum(bool(CITE.search(s)) for s in sents),
            "chars": len(CITE.sub("", body).strip())}


def compact_notes(notes, budget_chars, spread=0):
    """A journal that fits a small context (LiteRT-LM at 4k tokens): decisions first, then open issues,
    then actions, newest first within each, then the most recent other notes, kept in chronological
    order. The same priorities as the reading restart (docs/voxsumdroid-integration.md §4.4).

    spread=k (long-meeting variant, proposed): newest-first keeps mostly the end of a 3 h meeting, so the
    timeline is cut into k equal parts, each gets the budget share of its notes' length, the same priorities
    apply inside each part, and what a part leaves unused goes to the others."""
    key = {"DECISION": 0, "OPEN-ISSUE": 1, "ACTION": 2}
    cost = [len(n.get("text", "")) + 24 for n in notes]
    order = sorted(range(len(notes)), key=lambda i: (key.get((notes[i].get("tag") or "").upper(), 3), -i))
    chosen, used = set(), 0
    if spread and sum(cost) > budget_chars:
        secs = [_sec(n.get("ts", "0:00")) for n in notes]
        end = max(secs) + 1
        part = [min(spread - 1, s * spread // end) for s in secs]
        total = sum(cost)
        share = [budget_chars * sum(c for c, p in zip(cost, part) if p == k) / total for k in range(spread)]
        spent = [0] * spread
        for i in order:                                  # first pass: each part within its own share
            if spent[part[i]] + cost[i] <= share[part[i]]:
                chosen.add(i); spent[part[i]] += cost[i]; used += cost[i]
    for i in order:                                      # the remaining budget (all of it without spread)
        if i not in chosen and used + cost[i] <= budget_chars:
            chosen.add(i)
            used += cost[i]
    return [notes[i] for i in sorted(chosen)]


def _sec(ts):
    s = 0
    for x in str(ts).split(":"):
        s = s * 60 + int(x) if x.isdigit() else s * 60
    return s
