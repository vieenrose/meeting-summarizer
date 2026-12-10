#!/usr/bin/env python3
"""Issue #11 (PrimeMinutes): deterministic transcript-language router + language-matched Prime6 prompts.

Zero third-party dependency (stdlib only, no regex lookbehind tricks, ports 1:1 to Kotlin / Swift).

  detect(transcript)  -> LangResult(lang in {"en", "zh-TW", "zh-CN"}, evidence counters)
  classify(transcript) -> "en" | "zh-TW" | "zh-CN"
  summary_prompt(lang, tx) / title_prompt(lang, outline) -> the full user message for Prime6
  split_plan(raw) -> (plan line or None, summary without the plan line)
  split_sentences(text) / first_sentence(text, lang) -> portable sentence units (anchors stay with their sentence)

Algorithm (frozen contract, see docs/issue11-multilingual-eval-spec.md section 2):
  1. strip per line: leading [h:mm:ss]/[m:ss] timestamp, speaker tag (S1:, Speaker 2:, SPEAKER_03:, 講者1：, 说话人1：)
  2. strip URLs / e-mails / file paths, then Latin tokens that are pure numbers, contain a digit, or are all-caps
     acronyms (API, GPU, USB-C, H100) so that code-switched tech jargon does not vote for English
  3. count CJK ideographs (cjk) and English words (en_words; letters with inner ' or -)
  4. majority rule: Chinese iff cjk >= EN_WORD_CJK_EQUIV * en_words, else English
     (one English word carries about as much content as EN_WORD_CJK_EQUIV = 1.6 Chinese characters)
  5. Chinese script: count characters that exist only in Simplified (SIMP_ONLY) vs only in Traditional (TRAD_ONLY);
     zh-CN iff simp_hits > trad_hits; a tie, or no discriminative character, gives zh-TW (the app default)
  6. fewer than MIN_EVIDENCE units (cjk + English words) after stripping -> DEFAULT_LANG (zh-TW)
"""
import re
import sys
from collections import namedtuple
from os.path import abspath, dirname

sys.path.insert(0, dirname(abspath(__file__)))
from _zh_script_tables import SIMP_ONLY, TRAD_ONLY  # noqa: E402

EN, ZH_TW, ZH_CN = "en", "zh-TW", "zh-CN"
LANGS = (EN, ZH_TW, ZH_CN)
DEFAULT_LANG = ZH_TW
EN_WORD_CJK_EQUIV = 1.6
MIN_EVIDENCE = 20

_SIMP, _TRAD = frozenset(SIMP_ONLY), frozenset(TRAD_ONLY)

LangResult = namedtuple("LangResult", "lang cjk en_words simp_hits trad_hits evidence reason")

# --- 1. line prefixes -------------------------------------------------------------------------------------------------
_TS = r"\[\s*(?:\d+:)?\d{1,3}:\d{2}\s*\]"   # minutes up to 3 digits: [100:00] (ami_adapter.fmt_ts of a 100+ minute meeting)
_SPEAKER = r"(?:S\d+|SPK\d*|SPEAKER[ _-]?\d+|Speaker[ _-]?\d+|spk[ _-]?\d+|講者\s*\d+|讲者\s*\d+|说话人\s*\d+|說話人\s*\d+|發言人\s*\d+|发言人\s*\d+)"
_PREFIX = re.compile(rf"^\s*(?:{_TS}\s*)?({_SPEAKER}\s*[:：]\s*)?", re.I)   # group 1 = the speaker tag, when present
_URL = re.compile(r"(?:https?://|www\.)\S+|\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b|(?:^|\s)(?:/[\w.-]+){2,}", re.I)
_ANYTS = re.compile(_TS)
_LEAD_TS = re.compile(rf"^\s*{_TS}\s*")
# Real speaker names ("Alex Chen:", "Dr. Lee:", "Mary-Jane O'Neil:") after a timestamp: 1-4 capitalised Latin words + colon.
_NAME_LABEL = re.compile(r"^[A-Z][A-Za-z.'’-]*(?:\s+[A-Z][A-Za-z.'’-]*){0,3}\s*[:：]\s*")
# Non-speech annotations: [Music], [Applause], [laughter], [inaudible 0:12], ♪ ... (start with a letter, so anchors never match)
_ANNOT = re.compile(r"\[[A-Za-z][^\]\n]{0,40}\]|[♪♫]+")
_LATIN = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:['’\-.][A-Za-z0-9]+)*|\d[\w.,:%\-]*")
_ENWORD = re.compile(r"^[A-Za-z]+(?:['’\-][A-Za-z]+)*$")
_ACRONYM = re.compile(r"^(?=.*[A-Z])[A-Z0-9]+(?:[-./][A-Z0-9]+)*$")   # API, GPU, USB-C, H100 (all caps / digits)


def _is_cjk(c):
    o = ord(c)
    return (0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or 0xF900 <= o <= 0xFAFF
            or 0x20000 <= o <= 0x2A6DF or 0x2A700 <= o <= 0x2EBEF)


def strip_markup(transcript):
    """Transcript text with speaker/timestamp prefixes, URLs, non-speech annotations and inline timestamps removed (one line per turn kept).
    At most ONE speaker label is stripped per line: a tagged turn "[0:05] S1: Budget: we ..." loses "S1:" only, the capitalised
    "Budget:" is speech; a named speaker ("Alex Chen:") is a label only when no S1/Speaker 2 tag was there."""
    out = []
    for line in transcript.splitlines():
        stamped = _LEAD_TS.match(line) is not None
        m = _PREFIX.match(line)
        tagged = m.group(1) is not None
        line = line[m.end():]
        if stamped and not tagged:
            line = _NAME_LABEL.sub("", line, count=1)       # a named speaker is a label, not English speech
        line = _ANNOT.sub(" ", line)
        line = _URL.sub(" ", line)
        line = _ANYTS.sub(" ", line)
        out.append(line)
    return "\n".join(out)


def count_units(transcript):
    """(cjk_chars, english_words, simp_hits, trad_hits) after the stripping of step 1-2."""
    text = strip_markup(transcript)
    cjk = simp = trad = 0
    for c in text:
        if _is_cjk(c):
            cjk += 1
            simp += c in _SIMP
            trad += c in _TRAD
    words = 0
    for tok in _LATIN.findall(text):
        if not _ENWORD.match(tok):          # contains a digit / separator forms such as 3.5, 10%, GPT4o
            continue
        if _ACRONYM.match(tok) and len(tok) > 1:
            continue                        # all-caps acronym; the single letters "I" and "A" stay English words
        words += 1
    return cjk, words, simp, trad


def detect(transcript, default=DEFAULT_LANG):
    cjk, words, simp, trad = count_units(transcript)
    ev = cjk + words
    if ev < MIN_EVIDENCE:
        return LangResult(default, cjk, words, simp, trad, ev, "min_evidence")
    if cjk < EN_WORD_CJK_EQUIV * words:
        return LangResult(EN, cjk, words, simp, trad, ev, "en_majority")
    if simp > trad:
        return LangResult(ZH_CN, cjk, words, simp, trad, ev, "zh_simplified_majority")
    return LangResult(ZH_TW, cjk, words, simp, trad, ev, "zh_traditional_or_tie")


def classify(transcript, default=DEFAULT_LANG):
    return detect(transcript, default).lang


def script_stats(text):
    """Simplified-only / Traditional-only hits and CJK count of a generated text (used by the gate)."""
    cjk = simp = trad = 0
    for c in text:
        if _is_cjk(c):
            cjk += 1
            simp += c in _SIMP
            trad += c in _TRAD
    return {"cjk": cjk, "simp_only": simp, "trad_only": trad}


# --- prompts ----------------------------------------------------------------------------------------------------------
# PROMPT_ZH_TW and TITLE_ZH_TW are byte-identical to prompts/summary_prompt.txt and prompts/title_prompt.txt of the
# Prime6 release bundle (checked by test_multilingual_gate.PromptTests.test_zh_tw_is_release_prompt when the bundle is
# present). {tx} = transcript, one line per turn "[m:ss] S1: text"; {outline} = "- title: first sentence" lines.
PROMPT_ZH_TW = """以下是一場會議或節目的完整逐字稿（含時間戳與講者）。請用繁體中文寫出一份易讀的會議摘要，讓沒參加會議的人能快速掌握重點：
- 依主題組織，不要依時間順序逐段記錄。分成 3 至 6 個主題，每個主題以獨立一行「## 主題名稱」開頭，下面用 2 至 5 句連貫的段落說明該主題的重點與結論。
- 句子要通順完整，一句可以包含同一段討論中相關的兩個事實，但不要堆砌細節；不寫客套、程序性的話，也不要重複。
- 每一句結尾都附上一個時間錨點「[分:秒]」，錨點是逐字稿中直接說出該事實的那一行的時間
- 全文約 1500 至 1900 字（依會議長度而定），內容要涵蓋會議的前段、中段與後段。
- 只寫逐字稿中明確出現的內容，不得推測，並遵守：
  1. 只有逐字稿中明確表示同意、通過或定案時，才寫「決定」「達成共識」；僅是提議、假設或「可能要」的，寫成「提出」「建議」「討論」。
  2. 只有逐字稿中明確說出的講者、部門或職稱才可作為主詞；不確定是誰說的，就不寫主詞。
  3. 數字、金額、日期、百分比必須逐字照抄原文，不要換算、不要湊整。
  4. 不要把不同時間點的內容合併成同一句，寧可少寫，不要補充背景。
- 動筆前先寫一行計畫，列出各主題及其在逐字稿中的時間範圍，格式為「# 計畫：主題一（起–迄）；主題二（起–迄）」，空一行後再寫摘要。

逐字稿：
{tx}"""

TITLE_ZH_TW = """以下是一場會議摘要各段的標題與首句。請為整場會議寫一個總標題：點出一個主軸，最多再帶兩個子題，不要逐項列舉；涵蓋全場，不偏重開頭；只用下列內容中出現的資訊，不提具體個股或人名；約 20 字，不超過 30 字，只輸出標題本身。

{outline}"""

# zh-CN: same sentences, Simplified script, mainland terminology only where the wording differs (摘要 -> 摘要, 逐字稿 -> 逐字稿).
PROMPT_ZH_CN = """以下是一场会议或节目的完整逐字稿（含时间戳与讲者）。请用简体中文写出一份易读的会议摘要，让没参加会议的人能快速掌握重点：
- 依主题组织，不要按时间顺序逐段记录。分成 3 至 6 个主题，每个主题以独立一行“## 主题名称”开头，下面用 2 至 5 句连贯的段落说明该主题的重点与结论。
- 句子要通顺完整，一句可以包含同一段讨论中相关的两个事实，但不要堆砌细节；不写客套、程序性的话，也不要重复。
- 每一句结尾都附上一个时间锚点“[分:秒]”，锚点是逐字稿中直接说出该事实的那一行的时间
- 全文约 1500 至 1900 字（依会议长度而定），内容要涵盖会议的前段、中段与后段。
- 只写逐字稿中明确出现的内容，不得推测，并遵守：
  1. 只有逐字稿中明确表示同意、通过或定案时，才写“决定”“达成共识”；仅是提议、假设或“可能要”的，写成“提出”“建议”“讨论”。
  2. 只有逐字稿中明确说出的讲者、部门或职称才可作为主语；不确定是谁说的，就不写主语。
  3. 数字、金额、日期、百分比必须逐字照抄原文，不要换算、不要凑整。
  4. 不要把不同时间点的内容合并成同一句，宁可少写，不要补充背景。
- 动笔前先写一行计划，列出各主题及其在逐字稿中的时间范围，格式为“# 计划：主题一（起–迄）；主题二（起–迄）”，空一行后再写摘要。

逐字稿：
{tx}"""

TITLE_ZH_CN = """以下是一场会议摘要各段的标题与首句。请为整场会议写一个总标题：点出一个主轴，最多再带两个子题，不要逐项列举；涵盖全场，不偏重开头；只用下列内容中出现的信息，不提具体个股或人名；约 20 字，不超过 30 字，只输出标题本身。

{outline}"""

# English: owner decision (Item 129, 2026-12-10): at most 4,500 characters (~650-750 words) per part, anchors excluded,
# to match the information density of 2,000 CJK characters. zh-TW / zh-CN keep the 1500-1900 character wording.
PROMPT_EN = """Below is the complete transcript of a meeting or program (with timestamps and speakers). Write an easy-to-read meeting summary in English, so that someone who did not attend can quickly grasp the key points:
- Organize by topic, not chronologically. Use 3 to 6 topics; start each topic on its own line with "## Topic name", followed by a connected paragraph of 2 to 5 sentences covering the topic's key points and conclusions.
- Write complete, fluent sentences; one sentence may combine two related facts from the same discussion, but do not pile on details; skip pleasantries and procedural talk, and do not repeat yourself.
- End every sentence with a timestamp anchor "[m:ss]": the time of the transcript line where that fact is stated directly
- Total length at most 4,500 characters (about 650 to 750 words) per part, depending on the meeting length, covering the beginning, middle and end of the meeting.
- Write only what is explicitly in the transcript; do not speculate, and follow these rules:
  1. Write "decided" or "agreed" only when the transcript explicitly shows agreement, approval or a final decision; mere proposals, hypotheticals or "we may need to" are written as "proposed", "suggested" or "discussed".
  2. Use as subject only a speaker, department or title that is explicitly named in the transcript; if it is unclear who said it, write no subject.
  3. Copy numbers, amounts, dates and percentages verbatim from the transcript; do not convert or round them.
  4. Do not merge content from different points in time into one sentence; write less rather than add background.
- Before writing, write one plan line listing each topic and its time range in the transcript, in the format "# Plan: Topic one (start–end); Topic two (start–end)", then a blank line, then the summary.

Transcript:
{tx}"""

TITLE_EN = """Below are the section titles and first sentences of a meeting summary. Write one overall title for the whole meeting: name one main thread and at most two sub-topics, without listing every item; cover the whole meeting, not just the beginning; use only information that appears below and do not name specific stocks or people; about 8 words, no more than 12 words (at most 80 characters), output the title only, on a single line.

{outline}"""

PROMPTS = {EN: PROMPT_EN, ZH_TW: PROMPT_ZH_TW, ZH_CN: PROMPT_ZH_CN}
TITLE_PROMPTS = {EN: TITLE_EN, ZH_TW: TITLE_ZH_TW, ZH_CN: TITLE_ZH_CN}
PLAN_LABEL = {EN: "# Plan:", ZH_TW: "# 計畫：", ZH_CN: "# 计划："}
# Title grammar (llama.cpp GBNF) per language. ONE forbidden set for every language, shared with clean_title() and the gate's
# check_title(): newline, carriage return, # [ ] and every quote character " “ ” 「 」. (The Prime6 release zh-TW grammar
# forbade only \n # [ ] 「 」 "; the superset only removes curly quotes and \r from the title space.)
TITLE_FORBIDDEN = '\n\r#[]"“”「」'
TITLE_FORBIDDEN_RE = re.compile("[" + re.escape(TITLE_FORBIDDEN) + "]")
_GBNF_FORBIDDEN = '\\n\\r#\\[\\]"“”「」'


def _title_grammar(lo, hi):
    return "root ::= [^" + _GBNF_FORBIDDEN + "]{" + f"{lo},{hi}" + "}"


TITLE_GRAMMAR = {ZH_TW: _title_grammar(4, 36), ZH_CN: _title_grammar(4, 36), EN: _title_grammar(4, 80)}
TITLE_LIMITS = {EN: (4, 80), ZH_TW: (4, 36), ZH_CN: (4, 36)}      # hard (grammar) bounds, characters
TITLE_SOFT_MAX = {EN: 80, ZH_TW: 30, ZH_CN: 30}                   # prompt says "no more than 30 chars" / 12 words
# Meta guard (Prime6 Q8): the model must not talk about the task. zh-TW regex is the release regex; zh-CN/EN are mirrors.
META_GUARD = {
    ZH_TW: r"備註|字數|句數|符合要求|依要求|根據要求|格式與內容|已嚴格遵守|時間錨點均|\*\*[（(]|^\s*[（(]|^\s*\[[\d:–\-, ]+\][；。]?\s*$",
    ZH_CN: r"备注|字数|句数|符合要求|按要求|根据要求|格式与内容|已严格遵守|时间锚点均|\*\*[（(]|^\s*[（(]|^\s*\[[\d:–\-, ]+\][；。]?\s*$",
    EN: r"(?i)\bnote:|word count|character count|as requested|per the instructions|in accordance with|all anchors|\*\*[(]|^\s*[(]|^\s*\[[\d:–\-, ]+\][;.]?\s*$",
}


def _check(lang):
    if lang not in PROMPTS:
        raise ValueError(f"unsupported language {lang!r}; expected one of {LANGS}")


def summary_prompt(lang, tx):
    """Full user message of the summary call (one user turn, thinking off). Transcript last."""
    _check(lang)
    return PROMPTS[lang].replace("{tx}", tx)


def title_prompt(lang, outline):
    _check(lang)
    return TITLE_PROMPTS[lang].replace("{outline}", outline)


def route(transcript):
    """One call for the app: detect the language and return everything language-specific."""
    r = detect(transcript)
    return {"lang": r.lang, "summary_prompt": summary_prompt(r.lang, transcript), "title_grammar": TITLE_GRAMMAR[r.lang],
            "title_limits": TITLE_LIMITS[r.lang], "meta_guard": META_GUARD[r.lang], "detail": r._asdict()}


# --- output post-processing helpers (shared with the gate) -------------------------------------------------------------
_PLAN = re.compile(r"^\s*#\s*(?:計畫|计划|計劃|Plan)\s*[:：].*$", re.I)


def split_plan(raw):
    """(plan line or None, summary). The plan line is the first '# Plan' / '# 計畫：' / '# 计划：' line; it is kept apart."""
    plan, kept = None, []
    for line in raw.splitlines():
        if plan is None and _PLAN.match(line):
            plan = line.strip()
            continue
        kept.append(line)
    return plan, "\n".join(kept).strip("\n")


_OUTLINE = re.compile(r"^##\s*(.+)\n+([^\n]*)", re.M)
_ANCHOR_STRIP = re.compile(r"\[[\d:]+\]")
_TRAIL_ANCHORS = re.compile(r"(?:\s*\[[\d:]+\])*")

# --- sentence units (portable: one forward scan, no lookbehind) ---------------------------------------------------------
# A sentence ends at 。！？, or at . ! ? that is followed by whitespace, "[" (an anchor) or the end of the text (closing quotes /
# brackets may sit in between). A '.' glued to the next character is never an end: 12.5%  v2.1  U.S.  a.m.  e.g.  file.txt.
# A '.' that follows a known abbreviation or a single capital initial is not an end either: Dr. Lee  Acme Inc.  J. Smith.
_ABBREVIATIONS = frozenset((
    "dr mr mrs ms prof sr jr st mt vs etc approx inc ltd co corp no fig eq vol dept est "
    "u.s u.k u.n e.g i.e a.m p.m ph.d jan feb mar apr jun jul aug sep sept oct nov dec").split())
_CLOSERS = '"\'”’）)]'


def _is_abbreviation(text, i):
    """text[i] == '.': does it end a known abbreviation or a single-capital initial ('J.')?"""
    j = i
    while j > 0 and (text[j - 1].isalnum() or text[j - 1] == "."):
        j -= 1
    tok = text[j:i]
    if tok.lower() in _ABBREVIATIONS:
        return True
    return len(tok) == 1 and tok.isalpha() and tok.isupper() and tok != "I"


def split_sentences(text):
    """Sentence units of one line / paragraph, terminator and the trailing [m:ss] anchor(s) included, whitespace trimmed."""
    out, start, i, n = [], 0, 0, len(text)
    while i < n:
        c = text[i]
        end = 0
        if c in "。！？":
            end = i + 1
        elif c in ".!?":
            j = i + 1
            while j < n and text[j] in ".!?":
                j += 1
            k = j
            while k < n and text[k] in _CLOSERS:
                k += 1
            if (k >= n or text[k].isspace() or text[k] == "[") and not (c == "." and j == i + 1 and _is_abbreviation(text, i)):
                end = k
        if end:
            end = _TRAIL_ANCHORS.match(text, end).end()
            unit = text[start:end].strip()
            if unit:
                out.append(unit)
            start = i = end
        else:
            i += 1
    rest = text[start:].strip()
    if rest:
        out.append(rest)
    return out


def first_sentence(text, lang):
    """First sentence of `text` (anchors removed); zh drops the closing 。 (the title prompt lists 'title：sentence' pairs)."""
    parts = split_sentences(_ANCHOR_STRIP.sub("", text).strip())
    first = parts[0] if parts else ""
    return first.rstrip("。").strip() if lang != EN else first


def title_outline(lang, prose):
    """Input of the title call: '- title: first sentence' per section (sections 決定/待辦/Decisions/Action items skipped)."""
    out = []
    for m in _OUTLINE.finditer(prose):
        t = m.group(1).strip()
        if t.startswith(("決定", "待辦", "决定", "待办")) or t.lower().startswith(("decision", "action")):
            continue
        first = first_sentence(m.group(2), lang)
        out.append(f"- {t}: {first}" if lang == EN else f"- {t}：{first}")
    return "\n".join(out)


def clean_title(title, lang):
    """Prime6 clean_title(): first non-blank line, strip every TITLE_FORBIDDEN character and * (all languages) and the spaces
    (zh), cut at 40 chars (zh) / 80 (en). The result never contains a character TITLE_GRAMMAR forbids."""
    first = next((ln for ln in title.splitlines() if ln.strip()), "")
    first = TITLE_FORBIDDEN_RE.sub("", first.replace("*", ""))
    if lang == EN:
        return first.strip()[:80]
    return re.sub(r"\s", "", first)[:40]


if __name__ == "__main__":
    import json
    data = sys.stdin.read() if len(sys.argv) < 2 else open(sys.argv[1], encoding="utf-8").read()
    print(json.dumps(detect(data)._asdict(), ensure_ascii=False))
