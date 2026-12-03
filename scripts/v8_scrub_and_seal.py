"""v8 Day 1: Localized ASR loop-span scrubber, rolling L_0->L_1->L_2 context ledger builder,
and cryptographically SHA256-sealed data/v8test/ split manifest builder (N=45).

Strict isolation rules:
- Never opens data/v6test/ or data/v5test/ directly; callers pass excluded IDs via Python args
  or an explicit external JSON/text file path.
- Pure CPU, zero external network/LLM calls.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Callable, Iterable, Optional, Sequence

# Valid timestamps: [m:ss], [mm:ss], [H:MM:SS], [HH:MM:SS]
TIMESTAMP_RE = re.compile(r"\[(\d{1,2}:\d{2}(?::\d{2})?)\]")
LINE_PREFIX_RE = re.compile(
    r"^(?P<ts>\[\d{1,2}:\d{2}(?::\d{2})?\])"
    r"(?P<ws1>\s*)"
    r"(?P<speaker>(?:[A-Za-z][A-Za-z0-9 _-]{0,20}|[\u4e00-\u9fff]{1,8})\s*[:：])?"
    r"(?P<ws2>\s*)"
    r"(?P<body>.*)$"
)
CJK_RE = re.compile(r"[\u4e00-\u9fff]")

# Intra-line repetition patterns:
# 1) Phrase loop: 2..60 char unit repeated >= 3 times (optionally separated by punctuation/spaces)
_PHRASE_LOOP_RE = re.compile(
    r"((?:[^\s，,。！？；：、]{2,60}?)"
    r"(?:[\s，,、]{0,3}[^\s，,。！？；：、]{1,20}){0,2})"
    r"(?:[\s，,。！？；、]{0,4}\1){2,}",
)
# 2) Single CJK character stutter repeated >= 4 times (e.g. 對對對對對 or 啊、啊、啊、啊)
_CHAR_STUTTER_RE = re.compile(r"([\u4e00-\u9fff])(?:[\s，,、]{0,2}\1){3,}")
# 3) Word-level English stutter repeated >= 3 times (case-insensitive)
_EN_WORD_LOOP_RE = re.compile(
    r"\b([A-Za-z]+(?:\s+[A-Za-z]+){0,5})\b(?:[\s,]{1,3}\1\b){2,}",
    re.IGNORECASE,
)
# Punctuation / whitespace normalizer for near-consecutive comparison
_NORM_RE = re.compile(r"[\s，,。！？；：、\.\!\?\-\"'「」『』（）()]+")

# Rolling ledger constants
LEDGER_MAX_TOKENS = 220
MAX_MEETING_TOKENS = 77_500
DEFAULT_PART_TOKENS = 32_000

# v8test manifest exact stratum counts (total N = 45)
V8TEST_STRATUM_COUNTS = {
    "track_b_v2": 12,
    "clean_zh_tw": 24,
    "en": 9,
}
V8TEST_TOTAL_N = sum(V8TEST_STRATUM_COUNTS.values())  # 45
MANIFEST_SCHEMA_VERSION = "v8test.manifest.v1"


@dataclass
class ScrubStats:
    """Structured per-meeting ASR scrub statistics."""

    loops_found: int
    spans_collapsed: int
    chars_before: int
    chars_after: int
    preserved_timestamps: int
    rep_hits: int
    in_localized_band: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ScrubResult:
    """Output of localized ASR loop-span scrubbing."""

    text: str
    stats: ScrubStats

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "stats": self.stats.to_dict()}


def _normalize_for_sim(text: str) -> str:
    return _NORM_RE.sub("", text).lower()


def _char_bigram_similarity(a: str, b: str) -> float:
    na, nb = _normalize_for_sim(a), _normalize_for_sim(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    if len(na) < 2 or len(nb) < 2:
        return 1.0 if na == nb else 0.0
    ba = {na[i : i + 2] for i in range(len(na) - 1)}
    bb = {nb[i : i + 2] for i in range(len(nb) - 1)}
    inter = len(ba & bb)
    union = len(ba | bb)
    return inter / union if union else 0.0


def _scrub_body_intraline(body: str) -> tuple[str, int, int]:
    """Collapse consecutive and near-consecutive phrase/stutter loops inside a single turn body.

    Returns (cleaned_body, loops_found, spans_collapsed).
    """
    if not body:
        return body, 0, 0

    loops_found = 0
    spans_collapsed = 0
    text = body

    # Pass 1: English multi-word / word loops (e.g. "thank you thank you thank you")
    def _en_repl(m: re.Match[str]) -> str:
        nonlocal loops_found, spans_collapsed
        unit = m.group(1)
        full = m.group(0)
        count = len(re.findall(r"\b" + re.escape(unit) + r"\b", full, flags=re.IGNORECASE))
        loops_found += 1
        spans_collapsed += max(1, count - 1)
        return unit

    text = _EN_WORD_LOOP_RE.sub(_en_repl, text)

    # Pass 2: CJK single-character stutters (e.g. "對對對對對")
    def _char_repl(m: re.Match[str]) -> str:
        nonlocal loops_found, spans_collapsed
        ch = m.group(1)
        count = m.group(0).count(ch)
        loops_found += 1
        spans_collapsed += max(1, count - 1)
        return ch

    text = _CHAR_STUTTER_RE.sub(_char_repl, text)

    # Pass 3: Repeated phrase loops (CJK or mixed, length >= 2, repeated >= 3x)
    # Iterate until stable in case nested repeats exist.
    for _ in range(3):
        found_this_round = False

        def _phrase_repl(m: re.Match[str]) -> str:
            nonlocal loops_found, spans_collapsed, found_this_round
            unit = m.group(1).strip()
            full = m.group(0)
            # Avoid collapsing pure numeric strings like "000000"
            if not unit or unit.isdigit():
                return full
            count = max(3, full.count(unit))
            loops_found += 1
            spans_collapsed += max(1, count - 1)
            found_this_round = True
            return unit

        new_text = _PHRASE_LOOP_RE.sub(_phrase_repl, text)
        text = new_text
        if not found_this_round:
            break

    # Pass 4: Near-consecutive clause-level repetitions separated by punctuation (e.g. minor ASR drift)
    tokens = re.split(r"([，,。！？；、])", text)
    if len(tokens) >= 5:
        clauses: list[tuple[str, str]] = []
        i = 0
        while i < len(tokens):
            seg = tokens[i]
            sep = tokens[i + 1] if i + 1 < len(tokens) else ""
            if seg or sep:
                clauses.append((seg, sep))
            i += 2

        out_clauses: list[tuple[str, str]] = []
        idx = 0
        while idx < len(clauses):
            seg, sep = clauses[idx]
            norm_cur = _normalize_for_sim(seg)
            if len(norm_cur) >= 3:
                run_end = idx + 1
                while run_end < len(clauses):
                    cand_seg, _ = clauses[run_end]
                    if _char_bigram_similarity(seg, cand_seg) >= 0.82:
                        run_end += 1
                    else:
                        break
                run_len = run_end - idx
                if run_len >= 3:
                    loops_found += 1
                    spans_collapsed += run_len - 1
                    # Keep the first occurrence and the terminal punctuation of the run
                    out_clauses.append((seg, clauses[run_end - 1][1] or sep))
                    idx = run_end
                    continue
            out_clauses.append((seg, sep))
            idx += 1
        text = "".join(s + p for s, p in out_clauses)

    return text, loops_found, spans_collapsed


def scrub_asr_loops(
    transcript: str,
    *,
    min_multiline_run: int = 3,
    multiline_sim_threshold: float = 0.85,
) -> ScrubResult:
    """Localized ASR loop-span scrubber.

    Detects and collapses consecutive / near-consecutive ASR stutter and phrase-loop
    repetitions (including localized rep_hits=1..4 spans inside noisy segments) while
    strictly preserving valid [mm:ss] / [H:MM:SS] timestamps, speaker labels, and
    surrounding non-loop turns.
    """
    chars_before = len(transcript)
    raw_lines = transcript.splitlines()

    parsed: list[dict[str, Any]] = []
    total_loops = 0
    total_collapsed = 0

    for line in raw_lines:
        m = LINE_PREFIX_RE.match(line)
        if m:
            prefix = f"{m.group('ts')}{m.group('ws1')}{m.group('speaker') or ''}{m.group('ws2')}"
            body = m.group("body")
            cleaned_body, lf, sc = _scrub_body_intraline(body)
            total_loops += lf
            total_collapsed += sc
            parsed.append(
                {
                    "has_ts": True,
                    "prefix": prefix,
                    "ts": m.group("ts"),
                    "speaker": m.group("speaker") or "",
                    "body": cleaned_body,
                    "line": prefix + cleaned_body,
                }
            )
        else:
            cleaned_body, lf, sc = _scrub_body_intraline(line)
            total_loops += lf
            total_collapsed += sc
            parsed.append(
                {
                    "has_ts": bool(TIMESTAMP_RE.search(line)),
                    "prefix": "",
                    "ts": "",
                    "speaker": "",
                    "body": cleaned_body,
                    "line": cleaned_body,
                }
            )

    # Multi-line consecutive / near-consecutive loop collapse:
    # Keep the first line of a repeated run (preserving its timestamp and speaker label)
    # and collapse the redundant repeated follow-up lines.
    kept_lines: list[str] = []
    i = 0
    n = len(parsed)
    while i < n:
        cur = parsed[i]
        cur_norm = _normalize_for_sim(cur["body"])
        if len(cur_norm) >= 4:
            j = i + 1
            while j < n:
                nxt = parsed[j]
                if _char_bigram_similarity(cur["body"], nxt["body"]) >= multiline_sim_threshold:
                    j += 1
                else:
                    break
            run_len = j - i
            if run_len >= min_multiline_run:
                total_loops += 1
                total_collapsed += run_len - 1
                kept_lines.append(cur["line"])
                i = j
                continue
        kept_lines.append(cur["line"])
        i += 1

    scrubbed_text = "\n".join(kept_lines)
    if transcript.endswith("\n") and scrubbed_text and not scrubbed_text.endswith("\n"):
        scrubbed_text += "\n"

    preserved_timestamps = len(TIMESTAMP_RE.findall(scrubbed_text))
    stats = ScrubStats(
        loops_found=total_loops,
        spans_collapsed=total_collapsed,
        chars_before=chars_before,
        chars_after=len(scrubbed_text),
        preserved_timestamps=preserved_timestamps,
        rep_hits=total_loops,
        in_localized_band=(1 <= total_loops <= 4),
    )
    return ScrubResult(text=scrubbed_text, stats=stats)


# ---------------------------------------------------------------------------
# Rolling L_0 -> L_1 -> L_2 Frozen Context Ledger Builder
# ---------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """Fast deterministic CPU token estimator calibrated for mixed zh-TW / EN text."""
    if not text:
        return 0
    cjk = len(CJK_RE.findall(text))
    non_cjk = len(text) - cjk
    # CJK chars ~= 1 token each; ASCII/EN text ~= 3.5 chars per token
    return cjk + math.ceil(non_cjk / 3.5)


def truncate_to_token_budget(
    text: str,
    max_tokens: int = LEDGER_MAX_TOKENS,
    token_counter: Optional[Callable[[str], int]] = None,
) -> str:
    """Truncate text cleanly to fit strictly within `max_tokens`."""
    counter = token_counter or estimate_tokens
    cleaned = text.strip()
    if not cleaned or counter(cleaned) <= max_tokens:
        return cleaned

    # Try sentence-boundary truncation first
    sents = [s for s in re.split(r"(?<=[。！？.!?\n])", cleaned) if s]
    acc = ""
    for s in sents:
        cand = (acc + s).strip()
        if counter(cand) <= max_tokens:
            acc = cand
        else:
            break
    if acc:
        return acc

    # Binary search character prefix if single long sentence exceeds budget
    lo, hi = 0, len(cleaned)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if counter(cleaned[:mid]) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    return cleaned[:lo].strip()


def format_ledger_handoff(
    ledger_index: int,
    ledger_text: str,
    *,
    max_tokens: int = LEDGER_MAX_TOKENS,
    token_counter: Optional[Callable[[str], int]] = None,
) -> tuple[str, int]:
    """Format `[前段摘要備忘 L_{k}]` block strictly within `max_tokens` (<= 220)."""
    counter = token_counter or estimate_tokens
    tag = f"[前段摘要備忘 L_{ledger_index}]"
    tag_tokens = counter(tag + "\n")
    body_budget = max(0, max_tokens - tag_tokens)
    body = truncate_to_token_budget(ledger_text, body_budget, token_counter=counter)
    block = f"{tag}\n{body}" if body else tag
    return block, counter(block)


@dataclass
class LedgerHandoffSpec:
    """Frozen context ledger handoff specification for part i of a long meeting."""

    part_id: str
    part_index: int
    part_tokens: int
    cumulative_tokens: int
    input_ledger_id: Optional[str]
    input_ledger_tag: Optional[str]
    input_ledger_block: str
    input_ledger_tokens: int
    output_ledger_id: str
    ledger_budget_tokens: int
    frozen: bool
    part_text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def partition_transcript_parts(
    transcript: str,
    *,
    part_token_budget: int = DEFAULT_PART_TOKENS,
    max_total_tokens: int = MAX_MEETING_TOKENS,
    token_counter: Optional[Callable[[str], int]] = None,
) -> list[str]:
    """Partition an ordered long transcript into parts (p0, p1, p2+) up to `max_total_tokens`."""
    counter = token_counter or estimate_tokens
    lines = [ln for ln in transcript.splitlines() if ln.strip()]
    if not lines:
        return []

    parts: list[str] = []
    cur_lines: list[str] = []
    cur_toks = 0
    total_toks = 0

    for ln in lines:
        ln_toks = counter(ln)
        if total_toks + ln_toks > max_total_tokens:
            break
        if cur_lines and cur_toks + ln_toks > part_token_budget:
            parts.append("\n".join(cur_lines))
            cur_lines = [ln]
            cur_toks = ln_toks
        else:
            cur_lines.append(ln)
            cur_toks += ln_toks
        total_toks += ln_toks

    if cur_lines:
        parts.append("\n".join(cur_lines))
    return parts


def build_rolling_ledger_specs(
    parts: Sequence[str],
    *,
    ledgers: Optional[Sequence[str]] = None,
    ledger_budget_tokens: int = LEDGER_MAX_TOKENS,
    max_total_tokens: int = MAX_MEETING_TOKENS,
    token_counter: Optional[Callable[[str], int]] = None,
    strict_total_cap: bool = True,
) -> list[LedgerHandoffSpec]:
    """Build ordered rolling `L_0 -> L_1 -> L_2` frozen context ledger handoff specs.

    - Part `p0` has no prior ledger and produces `L_0`.
    - Part `p_i` (`i >= 1`) links `[前段摘要備忘 L_{i-1}]` (frozen, <= 220 tokens) and produces `L_i`.
    - Validates total meeting token length <= `max_total_tokens` (77.5k default) when `strict_total_cap=True`.
    """
    if ledger_budget_tokens > LEDGER_MAX_TOKENS:
        raise ValueError(
            f"ledger_budget_tokens ({ledger_budget_tokens}) exceeds v8 cap ({LEDGER_MAX_TOKENS})"
        )
    if not parts:
        return []

    counter = token_counter or estimate_tokens
    specs: list[LedgerHandoffSpec] = []
    cumulative = 0

    for idx, part_text in enumerate(parts):
        part_toks = counter(part_text)
        cumulative += part_toks
        if strict_total_cap and cumulative > max_total_tokens:
            raise ValueError(
                f"Meeting total tokens ({cumulative}) exceed v8 cap ({max_total_tokens}) at p{idx}"
            )

        if idx == 0:
            in_id = None
            in_tag = None
            in_block = ""
            in_toks = 0
        else:
            in_id = f"L_{idx - 1}"
            in_tag = f"[前段摘要備忘 L_{idx - 1}]"
            raw_ledger = ledgers[idx - 1] if (ledgers is not None and idx - 1 < len(ledgers)) else ""
            in_block, in_toks = format_ledger_handoff(
                idx - 1,
                raw_ledger,
                max_tokens=ledger_budget_tokens,
                token_counter=counter,
            )
            if in_toks > ledger_budget_tokens:
                raise ValueError(
                    f"Ledger {in_id} tokens ({in_toks}) exceeded budget ({ledger_budget_tokens})"
                )

        specs.append(
            LedgerHandoffSpec(
                part_id=f"p{idx}",
                part_index=idx,
                part_tokens=part_toks,
                cumulative_tokens=cumulative,
                input_ledger_id=in_id,
                input_ledger_tag=in_tag,
                input_ledger_block=in_block,
                input_ledger_tokens=in_toks,
                output_ledger_id=f"L_{idx}",
                ledger_budget_tokens=ledger_budget_tokens,
                frozen=True,
                part_text=part_text,
            )
        )

    return specs


# ---------------------------------------------------------------------------
# SHA256-Sealed data/v8test/ Manifest Builder (N = 45)
# ---------------------------------------------------------------------------


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_hex(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def load_exclusion_ids(paths: Sequence[str | Path]) -> set[str]:
    """Load excluded meeting IDs from caller-provided external JSON or newline text files.

    Never hardcodes or opens data/v6test/ or data/v5test/ paths internally.
    """
    excluded: set[str] = set()
    for p in paths:
        path = Path(p)
        raw = path.read_text(encoding="utf-8").strip()
        if not raw:
            continue
        if path.suffix.lower() == ".json":
            obj = json.loads(raw)
            if isinstance(obj, list):
                for item in obj:
                    if isinstance(item, str) and item.strip():
                        excluded.add(item.strip())
                    elif isinstance(item, dict) and item.get("id"):
                        excluded.add(str(item["id"]).strip())
            elif isinstance(obj, dict):
                for key in ("ids", "heldout", "test", "items", "meetings"):
                    val = obj.get(key)
                    if isinstance(val, list):
                        for item in val:
                            if isinstance(item, str) and item.strip():
                                excluded.add(item.strip())
                            elif isinstance(item, dict) and item.get("id"):
                                excluded.add(str(item["id"]).strip())
        else:
            for ln in raw.splitlines():
                s = ln.strip()
                if s and not s.startswith("#"):
                    excluded.add(s)
    return excluded


def build_v8test_manifest(
    track_b_v2_items: Sequence[str | dict[str, Any]],
    clean_zh_tw_items: Sequence[str | dict[str, Any]],
    en_items: Sequence[str | dict[str, Any]],
    *,
    excluded_ids: Optional[Iterable[str]] = None,
    split_name: str = "v8test",
) -> dict[str, Any]:
    """Build a deterministic, cryptographically SHA256-sealed v8test split manifest (N=45).

    Strata requirements:
      - 12 held-out Track B v2 (`track_b_v2`)
      - 24 clean zh-TW (`clean_zh_tw`)
      -  9 EN (`en`)
      - Total N = 45
      - Exact 0 overlap with `excluded_ids` (raises ValueError on any intersection).
    """
    raw_strata = {
        "track_b_v2": list(track_b_v2_items),
        "clean_zh_tw": list(clean_zh_tw_items),
        "en": list(en_items),
    }

    for stratum, expected in V8TEST_STRATUM_COUNTS.items():
        actual = len(raw_strata[stratum])
        if actual != expected:
            raise ValueError(
                f"Stratum '{stratum}' must contain exactly {expected} items, got {actual}"
            )

    normalized_items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for stratum in ("track_b_v2", "clean_zh_tw", "en"):
        for entry in raw_strata[stratum]:
            if isinstance(entry, str):
                item_id = entry.strip()
                record: dict[str, Any] = {
                    "id": item_id,
                    "stratum": stratum,
                    "content_sha256": sha256_hex(f"{stratum}:{item_id}"),
                }
            elif isinstance(entry, dict):
                item_id = str(entry.get("id", "")).strip()
                content_hash = entry.get("content_sha256")
                if not content_hash:
                    if "text" in entry:
                        content_hash = sha256_hex(str(entry["text"]))
                    else:
                        content_hash = sha256_hex(_canonical_json_bytes(entry))
                record = {
                    "id": item_id,
                    "stratum": stratum,
                    "content_sha256": str(content_hash),
                }
                if "lang" in entry:
                    record["lang"] = str(entry["lang"])
                if "source" in entry:
                    record["source"] = str(entry["source"])
            else:
                raise TypeError(f"Unsupported manifest entry type: {type(entry).__name__}")

            if not item_id:
                raise ValueError(f"Empty item id in stratum '{stratum}'")
            if item_id in seen_ids:
                raise ValueError(f"Duplicate meeting id across v8test manifest: '{item_id}'")
            seen_ids.add(item_id)
            normalized_items.append(record)

    if len(normalized_items) != V8TEST_TOTAL_N:
        raise ValueError(f"Manifest total N must be {V8TEST_TOTAL_N}, got {len(normalized_items)}")

    excl_set = {str(x).strip() for x in (excluded_ids or ()) if str(x).strip()}
    overlap = sorted(seen_ids & excl_set)
    if overlap:
        raise ValueError(
            f"v8test manifest overlaps with excluded_ids ({len(overlap)} collisions): {overlap[:10]}"
        )

    # Deterministic canonical order
    normalized_items.sort(key=lambda r: (r["stratum"], r["id"]))
    excluded_sorted = sorted(excl_set)

    payload = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "split": split_name,
        "total_n": V8TEST_TOTAL_N,
        "stratum_counts": dict(V8TEST_STRATUM_COUNTS),
        "excluded_count": len(excluded_sorted),
        "excluded_ids_sha256": sha256_hex(_canonical_json_bytes(excluded_sorted)),
        "overlap_count": 0,
        "items": normalized_items,
    }
    manifest_sha256 = sha256_hex(_canonical_json_bytes(payload))
    return {
        **payload,
        "manifest_sha256": manifest_sha256,
        "sealed": True,
    }


def verify_v8test_manifest(
    manifest: dict[str, Any],
    *,
    excluded_ids: Optional[Iterable[str]] = None,
) -> bool:
    """Verify cryptographic SHA256 seal, stratum counts (12/24/9=45), uniqueness, and 0 overlap."""
    if not manifest.get("sealed"):
        raise ValueError("Manifest is not marked sealed")

    recorded_hash = manifest.get("manifest_sha256")
    payload = {k: v for k, v in manifest.items() if k not in ("manifest_sha256", "sealed")}
    expected_hash = sha256_hex(_canonical_json_bytes(payload))
    if recorded_hash != expected_hash:
        raise ValueError(
            f"Manifest SHA256 seal mismatch: recorded={recorded_hash}, computed={expected_hash}"
        )

    items = manifest.get("items") or []
    if len(items) != V8TEST_TOTAL_N:
        raise ValueError(f"Expected {V8TEST_TOTAL_N} items, got {len(items)}")

    counts = {k: 0 for k in V8TEST_STRATUM_COUNTS}
    ids: set[str] = set()
    for item in items:
        s = item.get("stratum")
        if s not in counts:
            raise ValueError(f"Unknown stratum: {s}")
        counts[s] += 1
        iid = item.get("id")
        if iid in ids:
            raise ValueError(f"Duplicate id in manifest: {iid}")
        ids.add(iid)

    if counts != V8TEST_STRATUM_COUNTS:
        raise ValueError(f"Invalid stratum counts: {counts} != {V8TEST_STRATUM_COUNTS}")

    if excluded_ids is not None:
        excl_set = {str(x).strip() for x in excluded_ids if str(x).strip()}
        overlap = sorted(ids & excl_set)
        if overlap:
            raise ValueError(f"Manifest overlaps with excluded_ids: {overlap[:10]}")

    return True


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="v8 ASR loop-span scrubber and v8test manifest sealer")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_scrub = sub.add_parser("scrub", help="Scrub localized ASR loop spans from a transcript file")
    p_scrub.add_argument("input", type=Path)
    p_scrub.add_argument("-o", "--output", type=Path, required=True)
    p_scrub.add_argument("--stats-out", type=Path, default=None)

    p_seal = sub.add_parser("seal", help="Build a SHA256-sealed v8test manifest (N=45)")
    p_seal.add_argument("--input-json", type=Path, required=True, help="JSON with track_b_v2, clean_zh_tw, en")
    p_seal.add_argument("--exclude-ids", type=Path, nargs="*", default=[], help="External exclusion ID files")
    p_seal.add_argument("-o", "--output", type=Path, required=True)

    args = ap.parse_args(argv)
    if args.cmd == "scrub":
        text = args.input.read_text(encoding="utf-8")
        res = scrub_asr_loops(text)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(res.text, encoding="utf-8")
        if args.stats_out:
            args.stats_out.parent.mkdir(parents=True, exist_ok=True)
            args.stats_out.write_text(
                json.dumps(res.stats.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return 0

    if args.cmd == "seal":
        data = json.loads(args.input_json.read_text(encoding="utf-8"))
        excl = load_exclusion_ids(args.exclude_ids)
        manifest = build_v8test_manifest(
            data["track_b_v2"],
            data["clean_zh_tw"],
            data["en"],
            excluded_ids=excl,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
