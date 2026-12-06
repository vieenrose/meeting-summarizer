"""Reading agent that keeps up with a live meeting on a phone CPU (Qwen3.5-2B Q4_0 on llama.cpp).

eval/journal_agent.py rebuilds every turn from scratch (journal view + window), so each turn pays
a full prefill. On a hybrid model (Qwen3.5: linear-attention layers carry a recurrent state)
llama-server can only reuse the KV cache when the new prompt *extends* the previous one -- a
prompt that diverges after a shared prefix is recomputed. So here the session is one growing
conversation:

  [system] [user: journal so far] ([user: window k] [assistant: actions] [user: check] [assistant: fixes])*

Each window costs only its own tokens plus the short check turn. When the conversation would pass
the context budget it restarts from [system] [user: whole journal]. The check turn verifies the
notes just written against the window, which is still in context (no re-prefill), replacing the
per-item verification that journal_agent runs after the meeting.

Arrival is simulated: window k is available when its last line has been spoken. From the server's
own counts (prompt tokens actually computed, tokens generated) and the phone's measured speeds,
the report gives, per session, the worst lag behind the live meeting and the wait after its end.
"""
import argparse
import difflib
import json
import os
import queue
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from eval.journal_agent import ACT, CITE, as_prose  # noqa: E402
from summarizer.ingest import parse_line, resolve_citation  # noqa: E402

WINDOW_TOKENS, CTX, OUTPUT_TOKENS, MAX_LOOKBACKS, LOOKBACK_LINES, MAX_ACTIONS = 2000, 32768, 1000, 2, 60, 8
# Reno7 CPU, 8 threads, Qwen3.5-2B Q4_0 (llama-bench pp512 / tg32); --phone-pp/--phone-tg per model.
# Each trace entry keeps its arrival time and token counts, so the timing can be recomputed.
PHONE_PP, PHONE_TG = 40.4, 8.8

SYSTEM = """你是會議閱讀助理，會議正在進行，你依序收到逐字稿片段（語音辨識結果，可能有錯字；講者標籤 S1、S2 不可靠，請從內容判斷身分，無法確定寫「發言者」）。
你有一本筆記本，記錄會議至今的重點。每收到一段，輸出動作，每行一個：
NOTE [時間] (類型) 內容 —— 新增筆記。類型為 DECISION、ACTION、NUMBER、OPEN-ISSUE 或 -。時間照抄本片段中的一行。內容寫誰主張什麼、數字、結果；建議與決議要分清，保留與通過要分清。
REVISE #編號 [時間] 內容 —— 本片段改變了先前某則筆記（例如先前保留、現在通過），改寫該則。
LOOKBACK 起始時間-結束時間 —— 需要重讀先前的逐字稿才能確認時使用。
NEXT —— 本片段處理完畢。
筆記是摘要，不是抄寫：每段最多 5 則，每則不超過 40 字，只記決議、待辦、數字、爭議與各方主張；程序性發言、寒暄、逐句內容都不要記。
只寫逐字稿中有的內容，不要推測。沒有重點就只輸出 NEXT。最後一行必須是 NEXT 或 LOOKBACK。

範例輸出：
NOTE [1:02:15] (NUMBER) 行政院資訊管理預算 7299 萬元，較去年增 1403 萬元，主要用於 AI 應用
NOTE [1:05:40] (OPEN-ISSUE) 許委員質疑原民會文化基金會補助遭刪減，主委稱將另案說明
NEXT"""

# Tuned harness for Gemma-4-E2B (--harness v1): fewer notes, a verbatim quote per note that the
# harness checks against the transcript, no attribution the excerpt does not state.
SYSTEM_V1 = """你是會議閱讀助理，會議正在進行，你依序收到逐字稿片段（語音辨識結果，可能有錯字；講者標籤 S1、S2 不可靠）。
每收到一段，輸出動作，每行一個：
NOTE [時間] (類型) 內容 「原文」 —— 新增筆記。類型為 DECISION（已作成的決議）、ACTION（待辦、負責者、期限）、NUMBER（數字）、OPEN-ISSUE（保留、爭議、未決）或 -。時間照抄本片段中的一行。句尾「」內照抄該行原文中最關鍵的 6 到 20 個字，一字不改。
REVISE #編號 [時間] 內容 「原文」 —— 本片段改變了先前某則筆記（例如先前保留、現在通過），改寫該則。
NEXT —— 本片段處理完畢。
規則：
- 每段最多 3 則，只記最重要的：決議、待辦、關鍵數字、爭議與結果。程序、寒暄、重複的論述不要記。
- 每則不超過 40 字。數字、條號、金額照抄原文。
- 不要寫出原文沒有明說的機關或人名；不確定是誰說的，就寫「委員」「官員」或「發言者」。
- 建議不是決議；保留不是通過。
- 沒有重點就只輸出 NEXT。最後一行必須是 NEXT。

範例輸出：
NOTE [1:02:15] (NUMBER) 資訊系統預算編列 1200 萬元，較去年增 300 萬元 「編列了一千二百萬元」
NOTE [1:05:40] (OPEN-ISSUE) 委員質疑補助遭刪減，官員稱將另案說明 「這部分我們會另案說明」
NEXT"""

SYSTEM_V3 = (SYSTEM_V1.replace("每段最多 3 則", "每段最多 5 則").replace(" 「原文」", "")
             .replace("句尾「」內照抄該行原文中最關鍵的 6 到 20 個字，一字不改。", "")
             .replace(" 「編列了一千二百萬元」", "").replace(" 「這部分我們會另案說明」", ""))

SYSTEM_V4 = SYSTEM_V3.replace("時間照抄本片段中的一行。", "時間照抄本片段中的一行。DECISION 與 NUMBER 句尾加「」，內照抄原文中最關鍵的 6 到 20 個字，一字不改。").replace(
    "資訊系統預算編列 1200 萬元，較去年增 300 萬元", "資訊系統預算編列 1200 萬元，較去年增 300 萬元 「編列了一千二百萬元」")

# v5 (2026-10): out of the parliament domain (AliMeeting business meetings) the v3 student filed
# proposals under decisions and listed every idea discussed as an action. v5 adds a PROPOSAL type
# (minutes section 討論要點) and makes DECISION and ACTION strict; the harness also reclassifies a
# DECISION worded as a proposal (reclassify_proposals).
SYSTEM_V5 = """你是會議閱讀助理，會議正在進行，你依序收到逐字稿片段（語音辨識結果，可能有錯字；講者標籤 S1、S2 不可靠）。
每收到一段，輸出動作，每行一個：
NOTE [時間] (類型) 內容 —— 新增筆記。時間照抄本片段中的一行。類型：
  DECISION：會中明確作成的決定（宣布通過、決定、定案、同意照辦）。只是提出或討論的方案不算。
  ACTION：已指派的待辦，要寫出負責者或期限；沒有人負責的想法不算。
  PROPOSAL：提出的建議、方案或討論中的做法，尚未決定。
  OPEN-ISSUE：保留、爭議、未決或待確認的事項。
  NUMBER：關鍵數字（金額、數量、比例、日期）。
  -：其他重要內容。
REVISE #編號 [時間] 內容 —— 本片段改變了先前某則筆記（例如先前保留、現在通過），改寫該則。
NEXT —— 本片段處理完畢。
規則：
- 每段最多 5 則，只記最重要的。程序、寒暄、重複的論述不要記。
- 每則不超過 40 字。數字、條號、金額照抄原文。
- 不要寫出原文沒有明說的機關或人名；不確定是誰說的，就寫「委員」「官員」或「發言者」。
- 建議不是決議；保留不是通過；討論過不等於要做。
- 沒有重點就只輸出 NEXT。最後一行必須是 NEXT。

範例輸出：
NOTE [1:02:15] (NUMBER) 資訊系統預算編列 1200 萬元，較去年增 300 萬元
NOTE [1:04:10] (PROPOSAL) 發言者建議改用線上報名，減少現場排隊
NOTE [1:05:40] (DECISION) 主席宣布本案照案通過
NOTE [1:06:20] (ACTION) 請主辦單位於兩週內提出書面報告
NEXT"""

# v7 (2026-10): on parliament meetings v5 still filed as decisions the reading of the previous
# minutes, statements of fact and existing plans, and as actions the reading of rules or reports of
# work already under way (section precision 61 % / 64 %). v7 states those exclusions; its training
# replies are the v5 teacher's with note types checked by the judge (distill/relabel_types.py).
SYSTEM_V7 = SYSTEM_V5.replace(
    "- 建議不是決議；保留不是通過；討論過不等於要做。",
    "- 建議不是決議；保留不是通過；討論過不等於要做。\n"
    "- 宣讀上次會議紀錄、朗讀法規條文、說明現況或既有計畫，都不是本次的 DECISION 或 ACTION；需要時記為 -。")

PROPOSAL_CUE = re.compile(r"^(建議|提議|可以|可考慮|考慮|希望|應該|應|或許|是否|討論|研議)|建議|提議|可考慮")


def reclassify_proposals(note):
    """A DECISION or ACTION note worded as a proposal ("建議…", "可考慮…") is a PROPOSAL."""
    tag = (note.get("tag") or "").upper()
    if tag in ("DECISION", "ACTION") and PROPOSAL_CUE.search(note["text"]) and not re.search(r"通過|決定|決議|同意|定案", note["text"]):
        note["tag"] = "PROPOSAL"
        return True
    return False

QUOTE = re.compile(r"^(.*?)\s*[「『]([^」』]+)[」』]\s*$")


def norm(t):
    return re.sub(r"[\s，。、！？：；,.!?:;「」『』（）()\-—…]", "", t)


def quote_found(quote, ts, lines):
    """The quote must appear (>= 80 % of it, contiguous) in the lines within 60 s of the cited time."""
    i = resolve_citation(ts, lines)
    if i is None:
        return False
    t0 = lines[i].start_s
    near = norm("".join(l.text for l in lines if abs(l.start_s - t0) <= 60))
    q = norm(quote)
    if len(q) < 4:
        return False
    m = difflib.SequenceMatcher(None, near, q, autojunk=False).find_longest_match(0, len(near), 0, len(q))
    return m.size >= 0.8 * len(q)


CHECK = """逐條核對你剛寫的筆記與本片段原文（數字、對象、誰主張、建議或決議、通過或保留）：
{notes}
有錯就輸出 FIX #編號 [時間] 改正後內容；原文找不到依據就輸出 DROP #編號；全部正確就只輸出 OK。"""

# Small models often drop the brackets around the time: accept "NOTE 24:35 (TYPE) text" too.
NOTE = re.compile(r"^\s*\[?(\d+:\d{2}(?::\d{2})?)\]?\s*(?:\((\w[\w-]*|-)\)\s*)?(.+)$")
OVERVIEW = """以下是一場會議的筆記：

{journal}

用三到五句話說明會議目的、主要爭點與結果。每句句尾附上它所依據的筆記時間 [時間]，時間必須照抄筆記中的時間。只輸出這幾句。"""


def similar(a, b):
    bg = lambda t: {t[i:i + 2] for i in range(len(t) - 1)}  # noqa: E731
    x, y = bg(a), bg(b)
    return len(x & y) / max(1, len(x | y))


NOTHINK = "<think>\n</think>\n"
FIX = re.compile(r"^\s*FIX\s*#(\d+)\s*(.*)$")
DROP = re.compile(r"^\s*DROP\s*#(\d+)")


def render(e):
    return f"#{e['id']} [{e['ts']}] " + (f"({e['tag']}) " if e["tag"] else "") + e["text"]


DUMP_PROMPTS = False


class Session:
    """One growing conversation on one server slot; restarts from the journal when too long."""

    def __init__(self, url, model, slot, count):
        self.url, self.model, self.slot, self.count = url.rstrip("/"), model, slot, count
        self.msgs, self.ctx_used = [], 0
        self.calls, self.restarts, self.prefill, self.decode, self.max_ctx = 0, 0, 0, 0, 0
        self.sort_notes = False
        self.phone_pp, self.phone_tg = PHONE_PP, PHONE_TG
        self.nothink = False
        self.system, self.quote, self.max_actions = SYSTEM, False, MAX_ACTIONS
        self.restart_budget, self.read_max_tokens = 0, OUTPUT_TOKENS
        self.consensus, self.consensus_temp, self.consensus_sim = 1, 0.6, 0.3
        self.ctx = CTX
        self.logprobs, self.last_lp = False, None   # per-token log-probs of each reply (eval/abstain.py)
        self.opencc = None                          # (to_model, from_model) converters, e.g. tw2s / s2tw

    def chat(self, content, max_tokens=OUTPUT_TOKENS, keep=True, stop_next=False, temperature=None):
        msgs = self.msgs + [{"role": "user", "content": content}]
        # A model that always thinks (LFM2.5-2.6B) gets its answer started after an empty think
        # block; the block stays in the history (preserve_thinking) so the next prompt still
        # extends the cached one.
        prefix = [{"role": "assistant", "content": NOTHINK}] if self.nothink else []
        kwargs = {"enable_thinking": False, **({"preserve_thinking": True} if self.nothink else {})}
        for attempt in range(3):
            r = requests.post(self.url + "/chat/completions", timeout=1800, json={
                "model": self.model, "messages": [{**x, "content": self.opencc[0].convert(x["content"])} for x in msgs + prefix]
                if self.opencc else msgs + prefix,
                "temperature": (temperature if temperature is not None else 0.2) + 0.3 * attempt,
                "max_tokens": max_tokens, "id_slot": self.slot, "cache_prompt": True,
                # Stop a reading turn at NEXT: small models ramble on to max_tokens otherwise.
                **({"stop": ["\nNEXT"]} if stop_next else {}),
                **({"logprobs": True, "top_logprobs": 1} if self.logprobs else {}),
                "chat_template_kwargs": kwargs}).json()
            if "choices" in r:
                break
        if "choices" not in r:
            raise RuntimeError(f"server error: {str(r)[:300]}")
        m = r["choices"][0]["message"]
        if self.opencc and m.get("content"):
            m["content"] = self.opencc[1].convert(m["content"])
        if not self.nothink and not (m.get("content") or "").strip() and m.get("reasoning_content"):
            self.nothink = True                     # the model thinks regardless: prefill from now on
            return self.chat(content, max_tokens, keep, stop_next)
        # llama-server reports what it actually computed (timings); vLLM only reports usage.
        u = r.get("usage", {})
        t = r.get("timings") or {"prompt_n": u.get("prompt_tokens", 0), "predicted_n": u.get("completion_tokens", 0)}
        self.calls += 1
        self.prefill += t["prompt_n"]
        self.decode += t["predicted_n"]
        self.ctx_used = t["prompt_n"] + t.get("cache_n", 0) + t["predicted_n"]
        self.max_ctx = max(self.max_ctx, self.ctx_used)
        raw = r["choices"][0]["message"]["content"] or ""
        if self.logprobs:
            self.last_lp = [[c.get("token", ""), round(c.get("logprob", 0.0), 4)]
                            for c in ((r["choices"][0].get("logprobs") or {}).get("content") or [])]
        if stop_next and r["choices"][0].get("finish_reason") == "stop":
            raw += "\nNEXT"                        # keep the history equal to what was generated
        out = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
        if keep:
            said = (NOTHINK + raw[len(NOTHINK):] if raw.startswith(NOTHINK) else NOTHINK + raw) if self.nothink else out
            self.msgs = msgs + [{"role": "assistant", "content": said}]
        return out, t["prompt_n"], t["predicted_n"]

    def restart(self, journal):
        self.restarts += bool(self.msgs)
        kept = [e for e in journal if not e.get("dropped")]
        if self.restart_budget and kept:
            # A long meeting's journal makes every restart a multi-minute prefill on the phone.
            # Keep decisions, open issues and actions first (newest first), then recent notes.
            key = {"DECISION": 0, "OPEN-ISSUE": 1, "ACTION": 2}
            order = sorted(range(len(kept)), key=lambda i: (key.get((kept[i]["tag"] or "").upper(), 3), -i))
            chosen, used = set(), 0
            for i in order:
                t = self.count(render(kept[i]))
                if used + t > self.restart_budget:
                    continue
                chosen.add(i)
                used += t
            rest = len(kept) - len(chosen)
            text = "\n".join(render(kept[i]) for i in sorted(chosen)) + (f"\n（另有 {rest} 則較早的筆記未列出）" if rest else "")
        else:
            text = "\n".join(map(render, kept))
        self.msgs = [{"role": "system", "content": self.system},
                     {"role": "user", "content": "## 筆記本（至今）\n" + (text or "（尚無筆記）")},
                     {"role": "assistant", "content": "NEXT"}]
        self.ctx_used = self.count(json.dumps(self.msgs, ensure_ascii=False))


def notes_cap(system, n):
    """The protocol text with another per-window note cap (deployment flag --notes-per-window)."""
    assert "每段最多 5 則" in system
    return system.replace("每段最多 5 則", f"每段最多 {n} 則")


def _secs(t):
    p = [int(x) for x in t.split(":")]
    return p[0] * 3600 + p[1] * 60 + p[2] if len(p) == 3 else p[0] * 60 + p[1]


def consensus_filter(samples, min_sim, proto):
    """NOTE lines of samples[0] confirmed by every other sample: a note there within 90 s of the
    same time and with character-bigram Jaccard >= min_sim. Other action lines of samples[0]
    (REVISE, LOOKBACK, NEXT) are kept as they are."""
    def notes(text):
        out = []
        for line in text.splitlines():
            m = ACT.match(line)
            if m and m.group(1) == "NOTE" and (n := NOTE.match(m.group(2).strip())):
                out.append((line, _secs(n.group(1)), n.group(3)))
        return out
    others = [notes(t) for t in samples[1:]]
    kept = []
    for line in samples[0].splitlines():
        m = ACT.match(line)
        if m and m.group(1) == "NOTE" and (n := NOTE.match(m.group(2).strip())):
            ts, text = _secs(n.group(1)), n.group(3)
            if all(any(abs(ts - t2) <= 90 and similar(text, x2) >= min_sim for _, t2, x2 in o) for o in others):
                kept.append(line)
            else:
                proto["unconfirmed"] = proto.get("unconfirmed", 0) + 1
        elif line.strip():
            kept.append(line)
    if not kept or kept[-1].strip() != "NEXT":
        kept.append("NEXT")
    return "\n".join(kept)


def windows_of(lines, count):
    out, cur, tok = [], [], 0
    for l in lines:
        t = count(l.render())
        if cur and tok + t > WINDOW_TOKENS:
            out.append(cur)
            cur, tok = [], 0
        cur.append(l)
        tok += t
    return out + ([cur] if cur else [])


def sort_notes(reply):
    """Put a reply's NOTE lines in time order (other lines keep their place): a small model (K2) writes a
    window's notes out of order although each time is right."""
    L = reply.splitlines()
    idx = [i for i, x in enumerate(L) if (m := ACT.match(x)) and m.group(1) == "NOTE"]
    def key(i):
        t = re.search(r"\d+:\d{2}(?::\d{2})?", L[i])
        return sum(int(v) * 60 ** j for j, v in enumerate(reversed(t.group(0).split(":")))) if t else -1
    for i, j in zip(idx, sorted(idx, key=key)):
        L[i] = reply.splitlines()[j]
    return "\n".join(L)


def run_session(s, text, check=True, overview_mode="llm", number_section=False):
    lines = [parse_line(l) for l in text.splitlines() if l.strip()]
    journal, trace, clock, worst_lag = [], [], 0.0, 0.0
    proto = {"lines": 0, "actions": 0, "capped": 0, "duplicates": 0, "quote_missing": 0, "quote_bad": 0}

    def quoted(n):
        """(text, quote) when the note passes the quote check (v1 harness), else None."""
        if not s.quote:
            return n.group(3), None
        q = QUOTE.match(n.group(3))
        if not q:
            proto["quote_missing"] += 1
            return (n.group(3), None) if s.quote == "soft" else None
        if not quote_found(q.group(2), n.group(1), lines):
            proto["quote_bad"] += 1
            return None
        return q.group(1).strip(), q.group(2)
    s.restart(journal)

    def cost(pp, tg):
        return pp / s.phone_pp + tg / s.phone_tg

    wins = windows_of(lines, s.count)
    for k, win in enumerate(wins, 1):
        block = "\n".join(l.render() for l in win)
        arrive = win[-1].start_s + 5                # the window's last line has been spoken
        clock = max(clock, arrive)
        need = s.count(block) + s.read_max_tokens * 2 + 600
        if s.ctx_used + need > s.ctx:
            s.restart(journal)
        user, n_lb, before = f"## 逐字稿片段 {k}\n{block}", 0, len(journal)
        while True:
            if s.consensus > 1 and not user.startswith("## 重讀"):
                # Self-consistency: sample the turn twice from the same cached prefix and keep only
                # the notes of the first that the second also wrote (close time, similar text). A
                # misread relation rarely repeats word for word; a fact read correctly does.
                samples, pp, tg = [], 0, 0
                for _ in range(s.consensus):
                    r_, p_, t_ = s.chat(user, max_tokens=s.read_max_tokens, stop_next=True, keep=False,
                                        temperature=s.consensus_temp)
                    samples.append(r_)
                    pp, tg = pp + p_, tg + t_
                reply = consensus_filter(samples, s.consensus_sim, proto)
                s.msgs = s.msgs + [{"role": "user", "content": user}, {"role": "assistant", "content": reply}]
            else:
                pre = s.msgs + [{"role": "user", "content": user}]
                reply, pp, tg = s.chat(user, max_tokens=s.read_max_tokens, stop_next=True)
            clock += cost(pp, tg)
            trace.append({"window": k, "arrive": arrive, "pp": pp, "tg": tg, "reply": reply,
                          **({"lp": s.last_lp} if s.logprobs else {}),
                          **({"prompt": pre} if DUMP_PROMPTS and s.consensus <= 1 else {})})
            proto["lines"] += sum(1 for x in reply.splitlines() if x.strip())
            proto["actions"] += sum(1 for x in reply.splitlines() if ACT.match(x))
            want_lb, n_act = None, 0
            for line in (sort_notes(reply) if s.sort_notes else reply).splitlines():
                m = ACT.match(line)
                if m and m.group(1) in ("NOTE", "REVISE"):
                    n_act += 1
                    if n_act > s.max_actions:         # a small model can loop on one action
                        proto["capped"] += 1
                        continue
                if not m:
                    continue
                act, rest = m.group(1), m.group(2).strip()
                if act == "NOTE" and (n := NOTE.match(rest)) and resolve_citation(n.group(1), lines) is not None:
                    if (tq := quoted(n)) is None:
                        continue                    # no verbatim quote, or it is not in the transcript
                    if any(similar(tq[0], e["text"]) > 0.6 for e in journal[-30:]):
                        proto["duplicates"] += 1
                        continue                    # the same point restated at a later line
                    journal.append({"id": len(journal) + 1, "window": k, "ts": n.group(1), "tag": n.group(2),
                                    "text": tq[0], **({"quote": tq[1]} if tq[1] else {})})
                elif act == "REVISE" and (r := re.match(r"#(\d+)\s*(.*)$", rest)):
                    i = int(r.group(1)) - 1
                    if 0 <= i < len(journal) and (n := NOTE.match(r.group(2))) and (tq := quoted(n)) and not any(
                            similar(tq[0], e["text"]) > 0.6 for j, e in enumerate(journal) if j != i):
                        journal[i].update(ts=n.group(1), tag=n.group(2) or journal[i]["tag"], text=tq[0], revised=k)
                elif act == "LOOKBACK" and n_lb < MAX_LOOKBACKS:
                    want_lb = rest
            if not want_lb:
                break
            ts = re.findall(r"\d+:\d{2}(?::\d{2})?", want_lb)
            i0 = resolve_citation(ts[0], lines) if ts else None
            i1 = resolve_citation(ts[-1], lines) if ts else None
            if i0 is None:
                break
            user = "## 重讀的先前逐字稿\n" + "\n".join(l.render() for l in lines[i0:max(i0 + 1, (i1 or i0) + 1)][:LOOKBACK_LINES])
            n_lb += 1
        new = [e for e in journal[before:] if not e.get("dropped")]
        if check and new:
            reply, pp, tg = s.chat(CHECK.format(notes="\n".join(map(render, new))), max_tokens=600)
            clock += cost(pp, tg)
            trace.append({"window": k, "arrive": arrive, "pp": pp, "tg": tg, "check": reply})
            for line in reply.splitlines():
                if (m := DROP.match(line)) and before < int(m.group(1)) <= len(journal):
                    journal[int(m.group(1)) - 1]["dropped"] = True
                elif (m := FIX.match(line)) and before < int(m.group(1)) <= len(journal) and (n := NOTE.match(m.group(2))):
                    i = int(m.group(1)) - 1
                    if resolve_citation(n.group(1), lines) is not None and not any(
                            similar(n.group(3), e["text"]) > 0.6 for j, e in enumerate(journal) if j != i):
                        journal[i].update(ts=n.group(1), text=n.group(3), fixed=k)
        worst_lag = max(worst_lag, clock - arrive)
    kept = [e for e in journal if not e.get("dropped")]
    # A small model merges and invents at the reduce step, so the minutes are assembled from the
    # checked notes by type; the model only writes the overview.
    if s.system[:200] in (SYSTEM_V5[:200], SYSTEM_V7[:200]):
        for e in kept:
            if reclassify_proposals(e):
                proto["reclassified"] = proto.get("reclassified", 0) + 1
    sections = {"決議事項": ["DECISION"], "待辦與負責人": ["ACTION"], "保留與未決": ["OPEN-ISSUE"],
                **({"討論要點": ["PROPOSAL", "-"]} if s.system[:200] in (SYSTEM_V5[:200], SYSTEM_V7[:200]) else {}),
                **({"重要數字": ["NUMBER"]} if number_section else {})}
    out = []
    for title, tags in sections.items():
        items = [e for e in kept if (e["tag"] or "").upper() in tags]
        out += [f"【{title}】"] + ([f"- {e['text'].rstrip('。')} [{e['ts']}]" for e in items] or ["- 無"])
    if overview_mode == "none":
        minutes = "\n".join(out)
        end = lines[-1].start_s + 5
        return journal, minutes, trace, {"meeting_s": end, "worst_lag_s": round(worst_lag),
                                         "after_end_s": round(clock - end), "windows": len(wins), "protocol": proto}
    s.msgs = []                                     # a fresh, short context
    digest = "\n".join(f"[{e['ts']}] " + (f"({e['tag']}) " if e["tag"] else "") + e["text"] for e in kept)
    overview, pp, tg = s.chat(OVERVIEW.format(journal=digest), max_tokens=400, keep=False)
    clock += cost(pp, tg)
    trace.append({"window": "overview", "arrive": lines[-1].start_s + 5, "pp": pp, "tg": tg, "overview": overview})
    known = {e["ts"] for e in kept}
    lines_ov = [l.strip() for l in re.split(r"(?<=。)", overview.replace("\n", "")) if CITE.search(l)
                and set(CITE.findall(l)) <= known]
    out += ["【會議概要】"] + ([f"- {l.lstrip('- ')}" for l in lines_ov] or ["- 無"])
    minutes = "\n".join(out)
    end = lines[-1].start_s + 5
    timing = {"meeting_s": end, "worst_lag_s": round(worst_lag), "after_end_s": round(clock - end),
              "windows": len(wins), "protocol": proto}
    return journal, minutes, trace, timing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8095/v1")
    ap.add_argument("--model", default="q2b")
    ap.add_argument("--split", default="data/split_v2.json")
    ap.add_argument("--transcripts", default="data/v2/transcripts", help="one or more dirs, comma-separated")
    ap.add_argument("--out", required=True)
    ap.add_argument("--parallel", type=int, default=4, help="must not exceed the server's -np")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--split-key", default="heldout", help="which session list of --split to run")
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--nothink-prefill", action="store_true", help="for models that always think")
    ap.add_argument("--window-tokens", type=int, default=0, help="override the window size (default WINDOW_TOKENS)")
    ap.add_argument("--logprobs", action="store_true", help="store each reading reply's token log-probs in the trace")
    ap.add_argument("--dump-prompts", action="store_true", help="store each reading call's exact prompt messages in the trace "
                    "(on-policy distillation rows, distill/opd_rows.py)")
    ap.add_argument("--harness", default="v0", choices=["v0", "v1", "v2", "v3", "v4", "v5", "v7"],
                    help="v0: bake-off protocol; v1: tuned for Gemma-4-E2B (3 notes/window, verbatim quote required "
                         "and checked); v2: 5 notes/window, a quote is checked when given, a note without one is kept; "
                         "v3: v2 without asking for quotes; v4: v3 with checked quotes on DECISION and NUMBER only; "
                         "v5: v3 + PROPOSAL type, strict DECISION/ACTION; v7: v5 + exclusions (minutes read out, rules, status)")
    ap.add_argument("--overview", default="llm", choices=["llm", "none"])
    ap.add_argument("--number-section", action="store_true", help="add NUMBER notes to the minutes")
    ap.add_argument("--read-max-tokens", type=int, default=OUTPUT_TOKENS, help="output cap of a reading turn")
    ap.add_argument("--ctx", type=int, default=CTX,
                    help="restart budget; the phone uses 8192 (its prefill slows with context depth)")
    ap.add_argument("--consensus", type=int, default=1, help="samples per reading turn; >1 keeps agreed notes only")
    ap.add_argument("--consensus-temp", type=float, default=0.6)
    ap.add_argument("--consensus-sim", type=float, default=0.3)
    ap.add_argument("--restart-journal-tokens", type=int, default=0,
                    help="compact the journal to this many tokens at a restart (0: whole journal)")
    ap.add_argument("--notes-per-window", type=int, default=0,
                    help="replace the protocol's 5 notes per window by this many (prompt text and harness cap)")
    ap.add_argument("--sort-notes", action="store_true", help="time-order each reply's NOTE lines before use")
    ap.add_argument("--opencc", default="", help="talk to the model in another script, e.g. tw2s:s2tw")
    ap.add_argument("--phone-pp", type=float, default=PHONE_PP, help="phone prefill tok/s for the timing model")
    ap.add_argument("--phone-tg", type=float, default=PHONE_TG, help="phone decode tok/s for the timing model")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.6-35B-A3B-FP8")
    count = lambda t: len(tok.encode(t, add_special_tokens=False))  # noqa: E731
    os.makedirs(a.out, exist_ok=True)

    slots = queue.Queue()                           # each session owns one server slot while it runs
    for k in range(a.parallel):
        slots.put(k)

    def one(i_sid):
        i, sid = i_sid
        if os.path.exists(os.path.join(a.out, sid + ".json")):
            return f"skip {sid}"
        slot = slots.get()
        try:
            return run_one(sid, slot)
        finally:
            slots.put(slot)

    def run_one(sid, slot):
        s = Session(a.url, a.model, slot, count)
        s.phone_pp, s.phone_tg = a.phone_pp, a.phone_tg
        s.nothink = a.nothink_prefill
        s.logprobs = a.logprobs
        global DUMP_PROMPTS
        DUMP_PROMPTS = a.dump_prompts
        s.sort_notes = a.sort_notes
        if a.opencc:
            import opencc
            s.opencc = tuple(opencc.OpenCC(c) for c in a.opencc.split(":"))
        if a.window_tokens:
            globals()["WINDOW_TOKENS"] = a.window_tokens
        s.restart_budget, s.read_max_tokens = a.restart_journal_tokens, a.read_max_tokens
        s.consensus, s.consensus_temp, s.consensus_sim = a.consensus, a.consensus_temp, a.consensus_sim
        s.ctx = a.ctx
        if a.harness == "v1":
            s.system, s.quote, s.max_actions = SYSTEM_V1, True, 4
        elif a.harness == "v2":
            s.system, s.quote, s.max_actions = SYSTEM_V1.replace("每段最多 3 則", "每段最多 5 則"), "soft", 6
        elif a.harness == "v3":
            s.system, s.quote, s.max_actions = SYSTEM_V3, False, 6
        elif a.harness == "v4":
            s.system, s.quote, s.max_actions = SYSTEM_V4, "soft", 6
        elif a.harness == "v5":
            s.system, s.quote, s.max_actions = SYSTEM_V5, False, 6
        elif a.harness == "v7":
            s.system, s.quote, s.max_actions = SYSTEM_V7, False, 6
        if a.notes_per_window:
            s.system = notes_cap(s.system, a.notes_per_window)
            s.max_actions = a.notes_per_window + 1
        path = next((os.path.join(d, sid + ".txt") for d in a.transcripts.split(",")
                     if os.path.exists(os.path.join(d, sid + ".txt"))), None)
        text = open(path, encoding="utf-8").read()
        journal, minutes, trace, timing = run_session(s, text, check=not a.no_check, overview_mode=a.overview,
                                                      number_section=a.number_section)
        notes = [{k: e[k] for k in ("id", "window", "ts", "text", "tag", "quote") if k in e} for e in journal if not e.get("dropped")]
        rec = {"notes": notes, "minutes": minutes, "prose": as_prose(minutes), "trace": trace, "timing": timing,
               "calls": s.calls, "restarts": s.restarts, "prefill_tokens": s.prefill, "decode_tokens": s.decode,
               "max_ctx": s.max_ctx, "dropped": sum(1 for e in journal if e.get("dropped")),
               "fixed": sum(1 for e in journal if e.get("fixed")), "revisions": sum(1 for e in journal if e.get("revised"))}
        json.dump(rec, open(os.path.join(a.out, sid + ".json"), "w", encoding="utf-8"), ensure_ascii=False)
        return (f"{sid}: {len(notes)} notes ({rec['dropped']} dropped, {rec['fixed']} fixed), {s.calls} calls, "
                f"{s.restarts} restarts, prefill {s.prefill} decode {s.decode} max ctx {s.max_ctx} | "
                f"meeting {timing['meeting_s'] / 60:.0f} min, worst lag {timing['worst_lag_s'] / 60:.1f} min, "
                f"minutes {timing['after_end_s'] / 60:.1f} min after end")

    sids = a.only or json.load(open(a.split))[a.split_key]
    with ThreadPoolExecutor(a.parallel) as ex:
        for line in ex.map(one, enumerate(sids)):
            print(line, flush=True)


if __name__ == "__main__":
    main()
