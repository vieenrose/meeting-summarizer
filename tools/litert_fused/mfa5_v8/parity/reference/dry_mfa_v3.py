import re
import sys
import opencc
import torch
from transformers import LogitsProcessor

sys.path.insert(0, "/home/luigi/orca/workspaces/meeting-summarizer/v8-day1-eval-scrubber")
from eval.qa_score_v8 import strip_citations_and_format

BRIEF_BREAKERS_V3 = [
    "##", "[", "]",
    "第", "條", "之", "項", "款",
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "零", "一", "二", "三", "四", "五", "六", "七", "八", "九", "十", "百", "千",
]

_S2TW = opencc.OpenCC("s2tw")
STATUTE_RE = re.compile(
    r"第\s*([零一二三四五六七八九十百千兩0-9]+)\s*條(?:\s*之\s*([零一二三四五六七八九十百千兩0-9]+))?"
)
STATUTE_CJK_PREFIX_RE = re.compile(
    r"第[零一二三四五六七八九十百千兩0-9]+(?:條(?:之[零一二三四五六七八九十百千兩0-9]+)?)?"
)

_CJK_DIGITS = {
    "零": 0, "〇": 0,
    "一": 1, "壹": 1,
    "二": 2, "貳": 2, "兩": 2,
    "三": 3, "參": 3,
    "四": 4, "肆": 4,
    "五": 5, "伍": 5,
    "六": 6, "陸": 6,
    "七": 7, "柒": 7,
    "八": 8, "捌": 8,
    "九": 9, "玖": 9,
}
_CJK_UNITS = {"十": 10, "拾": 10, "百": 100, "佰": 100, "千": 1000, "仟": 1000}


def cjk_num_to_int(s: str) -> str:
    """Normalize Arabic or CJK numeral string (including spoken digit-by-digit/hybrid) to canonical int string."""
    s = re.sub(r"\s+", "", s)
    if not s:
        return s
    if s.isdigit():
        return str(int(s))
    # Pure digit-by-digit (e.g. '一七三', '三五六')
    if not any(u in s for u in _CJK_UNITS):
        digits = []
        for ch in s:
            if ch in _CJK_DIGITS:
                digits.append(str(_CJK_DIGITS[ch]))
            elif ch.isdigit():
                digits.append(ch)
        if digits:
            return str(int("".join(digits)))
        return s

    # Hybrid spoken e.g. '一九十二' (192) -> leading digit(s) before a tens-unit without 百/千
    # If there are consecutive digits before a unit (e.g. '一九十' or '二二十'), parse leading digits as hundreds/thousands
    # Standard Chinese numeral parsing with hybrid fallback:
    total = 0
    current = 0
    for idx, ch in enumerate(s):
        if ch in _CJK_DIGITS:
            d = _CJK_DIGITS[ch]
            if d == 0:
                continue
            if current > 0:
                # Two consecutive digits without a unit in between (e.g., '一九十二' -> '一' then '九十')
                # Flush previous digit as positional *100 if next unit is 十, else digit-by-digit
                rest_has_ten = (idx + 1 < len(s) and s[idx + 1] in ("十", "拾"))
                if rest_has_ten:
                    total += current * 100
                else:
                    total = total * 10 + current
            current = d
        elif ch in _CJK_UNITS:
            u = _CJK_UNITS[ch]
            if current == 0:
                current = 1
            total += current * u
            current = 0
        elif ch.isdigit():
            current = int(ch)
    if current > 0:
        total += current
    return str(total)


def normalize_statute_match(m: re.Match) -> str:
    art = cjk_num_to_int(m.group(1))
    sub = m.group(2)
    if sub:
        return f"{art}-{cjk_num_to_int(sub)}"
    return art


def audit_statute_grounding(summary_text: str, transcript_text: str) -> dict:
    """Check that all 第X條(之Y) references in summary_text exist in s2tw-normalized transcript_text."""
    tx_tw = _S2TW.convert(transcript_text)
    tx_statutes = set()
    for m in STATUTE_RE.finditer(tx_tw):
        tx_statutes.add(normalize_statute_match(m))

    sum_statutes = []
    out_of_tx = []
    seen = set()
    for m in STATUTE_RE.finditer(summary_text):
        norm = normalize_statute_match(m)
        raw = m.group(0)
        if norm not in seen:
            seen.add(norm)
            sum_statutes.append({"raw": raw, "norm": norm})
            if norm not in tx_statutes:
                out_of_tx.append({"raw": raw, "norm": norm})

    return {
        "summary_statutes": sum_statutes,
        "out_of_transcript_statutes": out_of_tx,
        "count": len(out_of_tx),
    }


class DryMfaLogitsProcessorV3(LogitsProcessor):
    """1:1 Python port of C++ mfa::DryPenalty with statute/numeral sequence breakers."""

    def __init__(
        self,
        tokenizer,
        prompt_len: int,
        multiplier: float = 0.8,
        base: float = 1.75,
        allowed_length: int = 2,
        penalty_last_n: int = 128,
        sequence_breakers=None,
        match_substring: bool = True,
        cached_flags=None,
    ):
        self.prompt_len = prompt_len
        self.multiplier = multiplier
        self.base = base
        self.allowed_length = max(1, allowed_length)
        self.penalty_last_n = penalty_last_n
        if cached_flags is not None:
            self.breaker_flags = cached_flags
        else:
            breakers = list(sequence_breakers) if sequence_breakers is not None else list(BRIEF_BREAKERS_V3)
            vocab_size = len(tokenizer)
            self.breaker_flags = [False] * vocab_size
            for tid in range(vocab_size):
                piece = tokenizer.decode([tid], skip_special_tokens=False)
                if not piece:
                    continue
                for b in breakers:
                    if b and ((b in piece) if match_substring else (piece == b)):
                        self.breaker_flags[tid] = True
                        break

    def is_breaker(self, tok: int) -> bool:
        return 0 <= tok < len(self.breaker_flags) and self.breaker_flags[tok]

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.multiplier <= 0.0:
            return scores
        for b_idx in range(input_ids.shape[0]):
            gen = input_ids[b_idx, self.prompt_len:].tolist()
            total = len(gen)
            if total < 2:
                continue
            start_idx = (total - self.penalty_last_n) if (0 < self.penalty_last_n < total) else 0
            h = gen[start_idx:]
            length = len(h)
            if length < 2:
                continue
            last_tok = h[length - 1]
            if self.is_breaker(last_tok):
                continue

            max_match = {}
            vocab = scores.shape[-1]
            for i in range(length - 1):
                if h[i] != last_tok:
                    continue
                next_tok = h[i + 1]
                if next_tok < 0 or next_tok >= vocab or self.is_breaker(next_tok):
                    continue
                match_len = 1
                while (i - match_len) >= 0 and (length - 1 - match_len) >= 0:
                    prev_a = h[i - match_len]
                    prev_b = h[length - 1 - match_len]
                    if prev_a != prev_b or self.is_breaker(prev_a):
                        break
                    match_len += 1
                if match_len >= self.allowed_length:
                    if next_tok not in max_match or match_len > max_match[next_tok]:
                        max_match[next_tok] = match_len

            for tok, mlen in max_match.items():
                scores[b_idx, tok] -= self.multiplier * (self.base ** (mlen - self.allowed_length))
        return scores


class BriefStructGuardV3(LogitsProcessor):
    """SUMMARY_BRIEF_500 guard: max_h2=3 + frame-clone EOS + [446,488] EOS ramp + intra-sentence 5-CJK blocker."""

    _vocab_cache = {}

    def __init__(self, tokenizer, prompt_len: int, max_h2: int = 3):
        self.tok = tokenizer
        self.prompt_len = prompt_len
        self.max_h2 = max_h2
        self.eos_id = tokenizer.eos_token_id
        cache_key = len(tokenizer)
        if cache_key not in BriefStructGuardV3._vocab_cache:
            uncond_ids = []
            linestart_ids = []
            by_first_cjk = {}
            long_cjk = []
            for tid in range(len(tokenizer)):
                s = tokenizer.decode([tid], skip_special_tokens=False)
                if "##" in s or "\n#" in s:
                    uncond_ids.append(tid)
                elif s.lstrip().startswith("#"):
                    linestart_ids.append(tid)
                cjk = re.sub(r"[^\u4e00-\u9fff]", "", s)
                if cjk:
                    # Only consider CJK before any sentence boundary inside the token
                    pre_bound = re.split(r"[。！？\n]", s, maxsplit=1)[0]
                    cjk_pre = re.sub(r"[^\u4e00-\u9fff]", "", pre_bound)
                    if cjk_pre:
                        ch0 = cjk_pre[0]
                        by_first_cjk.setdefault(ch0, []).append((tid, cjk_pre))
                        if len(cjk_pre) >= 5:
                            long_cjk.append((tid, cjk_pre))
            BriefStructGuardV3._vocab_cache[cache_key] = (uncond_ids, linestart_ids, by_first_cjk, long_cjk)
        (
            self.uncond_h2_ids,
            self.linestart_h2_ids,
            self.by_first_cjk,
            self.long_cjk,
        ) = BriefStructGuardV3._vocab_cache[cache_key]

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        vocab_size = scores.shape[-1]
        for b_idx in range(input_ids.shape[0]):
            gen_ids = input_ids[b_idx, self.prompt_len:].tolist()
            if not gen_ids:
                continue
            txt = self.tok.decode(gen_ids, skip_special_tokens=True)
            lines = txt.split("\n")
            h2_count = sum(1 for ln in lines if ln.strip().startswith("## "))

            # 1. max_h2 = 3
            if h2_count >= self.max_h2:
                for tid in self.uncond_h2_ids:
                    if tid < vocab_size:
                        scores[b_idx, tid] = -1e9
                if txt.endswith("\n"):
                    for tid in self.linestart_h2_ids:
                        if tid < vocab_size:
                            scores[b_idx, tid] = -1e9

            # 2. Frame-clone EOS stop
            if txt.endswith("\n") and len(lines) >= 3:
                cur_sec_lines = []
                for ln in reversed(lines[:-1]):
                    s = ln.strip()
                    if s.startswith("## "):
                        break
                    if s:
                        cur_sec_lines.append(s)
                if len(cur_sec_lines) >= 3:
                    stems = [
                        (re.sub(r"[^\u4e00-\u9fff]", "", s)[:4], re.sub(r"[^\u4e00-\u9fff]", "", s)[-6:])
                        for s in cur_sec_lines
                    ]
                    if len(stems) >= 3 and stems[0] == stems[1] == stems[2] and stems[0][0]:
                        scores[b_idx, :] = -1e9
                        scores[b_idx, self.eos_id] = 0.0
                        continue

            # 3. C++ [446, 488] stripped-char EOS ramp + >=496 hard stop
            stripped_chars = len(strip_citations_and_format(txt))
            if stripped_chars >= 496:
                scores[b_idx, :] = -1e9
                scores[b_idx, self.eos_id] = 1e4
                continue
            at_boundary = txt.endswith(("。", "！", "？", "\n"))
            if at_boundary:
                if 446 <= stripped_chars <= 488:
                    delta = 14.0 * (stripped_chars - 446) / 42.0
                    scores[b_idx, self.eos_id] += delta
                elif 488 < stripped_chars < 496:
                    scores[b_idx, self.eos_id] += 18.0

            # 4. Intra-sentence non-statutory 5-CJK-char duplicate stem blocker
            active_sent = re.split(r"[。！？\n]", txt)[-1]
            cjk_active = re.sub(r"[^\u4e00-\u9fff]", "", active_sent)
            if len(cjk_active) >= 5:
                # Identify statutory spans in cjk_active to exempt 第...條 references
                exempt_mask = [False] * len(cjk_active)
                for m in STATUTE_CJK_PREFIX_RE.finditer(cjk_active):
                    for pos in range(m.start(), m.end()):
                        exempt_mask[pos] = True
                # Also exempt trailing partial statute e.g. "...第三百" at end of cjk_active
                trailing_m = re.search(r"第[零一二三四五六七八九十百千兩0-9]+$", cjk_active)
                if trailing_m:
                    for pos in range(trailing_m.start(), trailing_m.end()):
                        exempt_mask[pos] = True

                seen_5grams = set()
                for i in range(len(cjk_active) - 4):
                    if any(exempt_mask[i:i + 5]):
                        continue
                    g = cjk_active[i:i + 5]
                    if re.match(r"^第[零一二三四五六七八九十百千0-9]+條", g):
                        continue
                    seen_5grams.add(g)

                if seen_5grams:
                    penalized = set()
                    # Check boundary-crossing completions
                    for m_len in (1, 2, 3, 4):
                        prefix_need = 5 - m_len
                        if len(cjk_active) < prefix_need:
                            continue
                        tail = cjk_active[-prefix_need:]
                        # If tail is currently inside an exempt trailing statute, skip
                        if any(exempt_mask[-prefix_need:]):
                            continue
                        for g in seen_5grams:
                            if g.startswith(tail):
                                next_ch = g[prefix_need]
                                rest = g[prefix_need:]
                                for tid, cjk_pre in self.by_first_cjk.get(next_ch, ()):
                                    if len(cjk_pre) >= m_len and cjk_pre[:m_len] == rest:
                                        penalized.add(tid)
                    # Check long tokens containing a seen 5-gram internally
                    for tid, cjk_pre in self.long_cjk:
                        if any(g in cjk_pre for g in seen_5grams):
                            penalized.add(tid)

                    for tid in penalized:
                        if tid < vocab_size:
                            scores[b_idx, tid] -= 15.0

        return scores
