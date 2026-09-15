"""Controller-driven reading agent (protocol v1).

The controller, not the model, owns reading: every window is read in order and there is no
DONE action, so the model cannot stop early. Each window must yield notes or a counted
NOTHING-NEW. LOOKBACK is optional and budgeted; CORRECT appends an amendment instead of
rewriting an earlier note, so every call only appends to context.

Model output grammar per window (one block, lines in any order):
    NOTE:
    - [M:SS] S1: <prose with context>            optional tag first: (DECISION) (ACTION) (NUMBER) (OPEN-ISSUE)
    NOTHING-NEW: <reason>
    LOOKBACK: [M:SS]-[M:SS]
    CORRECT note <N>: <amended text>
"""
import json
import re
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from summarizer.ingest import Line, format_ts, parse_line, resolve_citation

TAGS = ("DECISION", "ACTION", "NUMBER", "OPEN-ISSUE")

SYSTEM_PROMPT = """你是會議閱讀助理。你會依序看到一場會議逐字稿的每個片段（WINDOW），逐字稿為語音辨識結果，可能有錯字。
每個片段你只能看一次，看完後必須寫下筆記，最後才會用筆記寫摘要。

每行逐字稿格式：[時間] 講者: 內容
注意：講者標籤（S1、S2）由語音辨識自動判斷，常把不同的人標成同一位，不可據此判斷是誰發言。請從發言內容找出身分（例如「主席」「某某委員」「某部長」「某局長」）；無法確定時寫「發言者」，不要猜測。

針對目前片段，以繁體中文輸出：第一行寫 NOTE:，接著每則筆記自成一行，以「- 」開頭，
先照抄一個本片段真實存在的時間並用方括號包住，再寫發言者身分與冒號，最後寫出完整的一句話。
句子要寫出實際內容（誰主張什麼、通過或否決、金額與日期），不要照抄本說明的字句。
若該則筆記屬於決議、待辦、數字或未決爭點，可在時間之前加上 (DECISION)、(ACTION)、(NUMBER) 或 (OPEN-ISSUE)。

規則：
1. 每則筆記開頭的 [時間] 必須完全照抄本片段中真實存在的一行時間，不可自行編造。
2. 寫 1 到 4 則筆記，保留誰說了什麼、是否通過或反對、數字與條件。不確定的辨識錯字請依上下文判斷，無法判斷就照原文並註明。
   新的提案、條文、主張、質詢、答覆、爭點都是新資訊，即使尚未有決議也必須記錄；標籤只是輔助，不是記錄的門檻。
3. 只有當本片段只有靜音、程序性發言（如點名、休息、宣布開會）或與前面筆記完全重複時，才可改輸出一行：NOTHING-NEW: 原因
4. 若需要回看先前內容才能理解，可額外輸出一行：LOOKBACK: [時間]-[時間]（每個片段最多一次）
5. 若本片段內容推翻或修正了先前筆記，輸出：CORRECT note 編號: 修正後內容（不要改寫舊筆記）
只輸出上述格式，不要輸出其他文字。"""

# Tolerant by design. Teachers and students alike write the note line several ways -- "- [t] x",
# "NOTE: [t] x", "1. [t] x", or a bare "[t] x" -- and a parser that accepts only one of them
# silently deletes good content: the strict version rejected 153 valid notes per session while the
# model was reading the meeting correctly. Accept any leading marker, require only the timestamp.
_NOTE_RE = re.compile(
    r"^(?:NOTE\s*[:：]|[-*\u2022]|\d+[.、)])?\s*"
    r"(?:[\(（](DECISION|ACTION|NUMBER|OPEN-ISSUE)[\)）]\s*)?"
    r"[\[［](\d{1,2}(?::\d{2}){1,2})[\]］]\s*(.+)$")
_NOTHING_RE = re.compile(r"^NOTHING-NEW\s*[:：]\s*(.*)$")
_LOOKBACK_RE = re.compile(r"^LOOKBACK\s*[:：]\s*[\[［](\d{1,2}(?::\d{2}){1,2})[\]］]\s*[-~]\s*[\[［](\d{1,2}(?::\d{2}){1,2})[\]］]\s*$")
_CORRECT_RE = re.compile(r"^CORRECT\s+note\s*(\d+)\s*[:：]\s*(.+)$")


@dataclass
class Note:
    id: int
    window: int
    ts: str
    text: str
    tag: Optional[str] = None
    corrects: Optional[int] = None

    def render(self) -> str:
        head = f"note {self.id}: "
        if self.corrects is not None:
            head += f"(CORRECTS note {self.corrects}) "
        if self.tag:
            head += f"({self.tag}) "
        return f"{head}[{self.ts}] {self.text}"


@dataclass
class ParsedTurn:
    notes: List[Tuple[Optional[str], str, str]] = field(default_factory=list)  # (tag, ts, text)
    nothing_new: Optional[str] = None
    lookback: Optional[Tuple[str, str]] = None
    corrections: List[Tuple[int, str]] = field(default_factory=list)
    rejected: List[str] = field(default_factory=list)


def parse_turn(text: str) -> ParsedTurn:
    """Tolerant parser: unrecognised lines are kept in `rejected` so they can be inspected."""
    out = ParsedTurn()
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line == "NOTE:" or line.startswith("<think>") or line.startswith("</think>"):
            continue
        if m := _NOTHING_RE.match(line):
            out.nothing_new = m.group(1).strip()
        elif m := _LOOKBACK_RE.match(line):
            out.lookback = (m.group(1), m.group(2))
        elif m := _CORRECT_RE.match(line):
            out.corrections.append((int(m.group(1)), m.group(2).strip()))
        elif m := _NOTE_RE.match(line):
            out.notes.append((m.group(1), m.group(2), m.group(3).strip()))
        else:
            out.rejected.append(line)
    return out


def make_windows(lines: List[Line], budget_tokens: int,
                 count_tokens: Callable[[str], int]) -> List[List[Line]]:
    """Greedy in-order packing on line boundaries; a single over-long line gets its own window."""
    windows: List[List[Line]] = []
    current: List[Line] = []
    used = 0
    for line in lines:
        cost = count_tokens(line.render()) + 1
        if current and used + cost > budget_tokens:
            windows.append(current)
            current, used = [], 0
        current.append(line)
        used += cost
    if current:
        windows.append(current)
    return windows


class ChatClient:
    """OpenAI-compatible chat endpoint (vLLM). Thinking is disabled for protocol calls."""

    def __init__(self, base_url: str, model: str, max_tokens: int = 800, temperature: float = 0.0):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.max_tokens, self.temperature = model, max_tokens, temperature

    def __call__(self, messages: List[Dict[str, str]]) -> str:
        body = json.dumps({
            "model": self.model, "messages": messages, "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "chat_template_kwargs": {"enable_thinking": False},
        }).encode()
        req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as resp:
            return json.load(resp)["choices"][0]["message"]["content"] or ""


@dataclass
class AgentConfig:
    window_tokens: int = 4000
    max_lookback_per_window: int = 1
    max_lookback_total: int = 4
    lookback_max_tokens: int = 600
    max_nothing_new_streak: int = 2
    nothing_new_min_chars: int = 200   # speech longer than this may not be skipped without a second look
    summary_points: int = 6


class ReadingAgent:
    def __init__(self, chat: Callable[[List[Dict[str, str]]], str],
                 count_tokens: Callable[[str], int], config: AgentConfig = AgentConfig()):
        self.chat, self.count_tokens, self.cfg = chat, count_tokens, config

    def run(self, transcript: str) -> Dict:
        lines = [parse_line(l) for l in transcript.splitlines() if l.strip()]
        windows = make_windows(lines, self.cfg.window_tokens, self.count_tokens)
        notes: List[Note] = []
        log: List[Dict] = []
        lookbacks_used, seen_ranges, nothing_streak = 0, set(), 0

        for k, window in enumerate(windows, 1):
            transcript_block = "\n".join(l.render() for l in window)
            speech_chars = sum(len(l.text) for l in window)
            allow_nothing_new = speech_chars < self.cfg.nothing_new_min_chars
            user = self._window_prompt(k, len(windows), notes, transcript_block, allow_nothing_new)
            messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
            window_lookbacks = 0
            visible = list(window)

            while True:
                reply = self.chat(messages)
                turn = parse_turn(reply)
                log.append({"window": k, "messages": list(messages), "reply": reply,
                            "rejected": turn.rejected})

                lb = turn.lookback
                if (lb and window_lookbacks < self.cfg.max_lookback_per_window
                        and lookbacks_used < self.cfg.max_lookback_total and lb not in seen_ranges):
                    retrieved = self._lookback(lines, lb)
                    seen_ranges.add(lb)
                    window_lookbacks += 1
                    lookbacks_used += 1
                    visible.extend(retrieved)
                    block = "\n".join(l.render() for l in retrieved) or "（此範圍沒有逐字稿）"
                    messages += [{"role": "assistant", "content": reply},
                                 {"role": "user", "content": f"LOOKBACK 結果:\n{block}\n\n請輸出本片段的筆記。"}]
                    continue
                break

            added = self._accept(turn, k, visible, notes, lines)
            if added == 0 and not allow_nothing_new:
                # Last resort: re-ask WITHOUT the prior notes. The notes are what suppressed the
                # answer, so removing them recovers the window instead of dropping it.
                bare = [{"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": self._window_prompt(
                            k, len(windows), notes, transcript_block, False, with_notes=False)}]
                reply = self.chat(bare)
                turn = parse_turn(reply)
                log.append({"window": k, "messages": bare, "reply": reply,
                            "rejected": turn.rejected, "retry": "no-notes-fallback"})
                added = self._accept(turn, k, visible, notes, lines)
            if added == 0 and turn.nothing_new is None:
                # Neither notes nor an explicit NOTHING-NEW: re-prompt once with the rules.
                messages += [{"role": "assistant", "content": reply},
                             {"role": "user", "content": "格式不符或時間不存在。請依規則重新輸出本片段的 NOTE（時間必須照抄逐字稿中的一行）。"}]
                reply = self.chat(messages)
                turn = parse_turn(reply)
                log.append({"window": k, "messages": list(messages), "reply": reply,
                            "rejected": turn.rejected, "retry": "format"})
                added = self._accept(turn, k, visible, notes, lines)

            if added == 0:
                nothing_streak += 1
                if nothing_streak > self.cfg.max_nothing_new_streak:
                    messages += [{"role": "assistant", "content": reply},
                                 {"role": "user", "content": "你已連續多個片段表示沒有新資訊。請再仔細閱讀本片段，至少記下一則具體內容。"}]
                    reply = self.chat(messages)
                    turn = parse_turn(reply)
                    log.append({"window": k, "messages": list(messages), "reply": reply,
                                "rejected": turn.rejected, "retry": "nothing-new-streak"})
                    if self._accept(turn, k, visible, notes):
                        nothing_streak = 0
            else:
                nothing_streak = 0

        notes_block = "\n".join(n.render() for n in notes)
        audit = self._audit(windows, notes, log)
        summary, summary_log = self._write(lines, notes, len(windows))
        log.extend(summary_log)
        return {
            "windows": len(windows),
            "notes": [n.__dict__ for n in notes],
            "notes_tokens": self.count_tokens(notes_block),
            "lookbacks": lookbacks_used,
            "windows_without_notes": [k for k in range(1, len(windows) + 1)
                                      if not any(n.window == k for n in notes)],
            "audit": audit,
            "summary": summary,
            "log": log,
        }

    def _window_prompt(self, k: int, total: int, notes: List[Note], block: str,
                       allow_nothing_new: bool, with_notes: bool = True) -> str:
        """A window with real speech is never offered the NOTHING-NEW exit.

        Measured on the 35B teacher: given prior notes, it answers NOTHING-NEW while *describing*
        the votes, numbers and decisions it just read, and that window is then lost. Carrying notes
        forward suppresses output, so the escape hatch is withdrawn whenever there is speech to note.
        """
        notes_block = "\n".join(n.render() for n in notes) or "（尚無筆記）"
        head = f"WINDOW {k}/{total}\n\n"
        if with_notes:
            head += f"NOTES\n{notes_block}\n\n"
        rule = ("" if allow_nothing_new else
                "本片段有實質發言，必須寫下 NOTE，不得輸出 NOTHING-NEW。"
                "即使主題與先前筆記相關，仍要記下本片段新增的細節（誰說了什麼、數字、表決結果、決議）。\n\n")
        return head + rule + f"TRANSCRIPT\n{block}"

    def _lookback(self, lines: List[Line], rng: Tuple[str, str]) -> List[Line]:
        start = parse_line(f"[{rng[0]}] x").start_s
        end = parse_line(f"[{rng[1]}] x").start_s
        picked, used = [], 0
        for line in lines:
            if start <= line.start_s <= end:
                cost = self.count_tokens(line.render()) + 1
                if used + cost > self.cfg.lookback_max_tokens:
                    break
                picked.append(line)
                used += cost
        return picked

    def _accept(self, turn: ParsedTurn, k: int, visible: List[Line], notes: List[Note],
                all_lines: Optional[List[Line]] = None) -> int:
        added = 0
        for tag, ts, text in turn.notes[:4]:
            if any(marker in text for marker in ("帶有前因後果", "完整句子筆記", "身分或姓名")):
                turn.rejected.append(f"copied the format description [{ts}] {text}")
                continue
            if resolve_citation(ts, visible) is None:
                if all_lines is not None and resolve_citation(ts, all_lines) is not None:
                    # Real line, earlier window: the anchor still resolves, so keep the note and
                    # count it rather than discarding content.
                    turn.rejected.append(f"out-of-window timestamp [{ts}] {text}")
                else:
                    turn.rejected.append(f"invented timestamp [{ts}] {text}")
                    continue
            notes.append(Note(id=len(notes) + 1, window=k, ts=format_ts(parse_line(f"[{ts}] x").start_s),
                              text=text, tag=tag))
            added += 1
        for target, text in turn.corrections:
            if 1 <= target <= len(notes):
                ref = notes[target - 1]
                notes.append(Note(id=len(notes) + 1, window=k, ts=ref.ts, text=text, corrects=target))
                added += 1
            else:
                turn.rejected.append(f"correction of unknown note {target}")
        return added

    def _audit(self, windows: List[List[Line]], notes: List[Note], log: List[Dict]) -> Dict:
        counts = {k: sum(1 for n in notes if n.window == k) for k in range(1, len(windows) + 1)}
        tagged = {k: sum(1 for n in notes if n.window == k and n.tag in ("DECISION", "ACTION"))
                  for k in counts}
        return {"notes_per_window": counts, "decision_or_action_per_window": tagged}

    def _write(self, lines: List[Line], notes: List[Note], n_windows: int) -> Tuple[List[str], List[Dict]]:
        notes_block = "\n".join(n.render() for n in notes)
        # Asking for more points than the notes support makes the writer invent content.
        n_points = max(1, min(self.cfg.summary_points, (len(notes) + 1) // 2 + 1))
        duration = lines[-1].start_s if lines else 0
        thirds = f"0:00–{format_ts(duration // 3)}、{format_ts(duration // 3)}–{format_ts(2 * duration // 3)}、{format_ts(2 * duration // 3)}–{format_ts(duration)}"
        prompt = (f"以下是整場會議依序寫下的筆記（note 編號越大越晚；CORRECTS 表示修正先前筆記，以修正後為準）。\n\n{notes_block}\n\n"
                  f"請寫出 {n_points} 點繁體中文會議摘要（總長不超過 550 字，只寫筆記中有的內容，不要推測立場或動機）：\n"
                  f"1. 每點一行，以「1.」「2.」編號開頭，句尾附上一個或多個出處時間，格式 [時間]，時間必須來自筆記。\n"
                  f"2. 優先寫決議、待辦與負責人、關鍵數字、爭議與未決事項，保留誰主張什麼。\n"
                  f"3. 會議前、中、後三段（{thirds}）每段至少一點。\n只輸出編號清單。")
        messages = [{"role": "user", "content": prompt}]
        log = []
        best: Tuple[List[str], List[str]] = ([], ["沒有編號清單"])
        for attempt in range(2):
            reply = self.chat(messages)
            points = [p.strip() for p in reply.splitlines() if re.match(r"^\s*\d+[.、]", p)]
            problems = self._check_summary(points, lines)
            log.append({"step": "write", "messages": list(messages), "reply": reply, "problems": problems})
            # A retry can come back worse; keep whichever attempt has fewer problems.
            if points and (not best[0] or len(problems) <= len(best[1])):
                best = (points, problems)
            if not problems:
                break
            messages += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": "請修正以下問題後重新輸出完整清單：\n" + "\n".join(problems)}]
        return best[0], log

    def _check_summary(self, points: List[str], lines: List[Line]) -> List[str]:
        """Every point needs a real citation; together they must reach each third of the meeting.

        Thirds are measured by transcript position, not clock time, so a long silent stretch
        cannot make a third impossible to cover.
        """
        problems = []
        if not points:
            return ["沒有編號清單"]
        covered = set()
        n = max(1, len(lines))
        for i, point in enumerate(points, 1):
            cites = re.findall(r"\[(\d{1,2}(?::\d{2}){1,2})\]", point)
            indices = [idx for idx in (resolve_citation(c, lines) for c in cites) if idx is not None]
            if not indices:
                problems.append(f"第 {i} 點沒有有效的出處時間")
            for idx in indices:
                covered.add(min(2, 3 * idx // n))
        missing = {0, 1, 2} - covered
        if missing:
            names = {0: "前段", 1: "中段", 2: "後段"}
            problems.append("缺少會議" + "、".join(names[m] for m in sorted(missing)) + "的內容")
        return problems
