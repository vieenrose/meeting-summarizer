"""v8 Master Plan v1.4: 3-mode suffix-scoped prompt builders.

Modes:
  1. TITLE
     - <= 32k suffix path: `[Shared Transcript 0..N]` + TITLE_SUFFIX, returning exact
       `prefix_len` so C++ hot-KV cache rewind aligns byte-for-byte with SUMMARY_BRIEF_500.
     - > 32k path: strips `##` headings and `[mm:ss]` / `[H:MM:SS]` timestamps from merged
       `[L_final + Briefs]` before formatting the TITLE prompt.
  2. SUMMARY_BRIEF_500
     - `[Shared Transcript 0..N]` + optional rolling ledger `[前段摘要備忘 L_k]`
       + SUMMARY_BRIEF_500_SUFFIX.
  3. RAG_QA
     - Query-Sandwich: user Query appears both BEFORE chunks (defeating Bolt-E4B layers 0..23
       causal KV-sharing blindness) and AFTER chunks with explicit citation/abstention suffix.
     - Reverse-U ordering: [R1, R2, R3, R4, ...] -> [R1, R3, R5, ..., R6, R4, R2]
       (R1 at start, R2 at end, K <= 8, <= 14k token budget).
     - Short citation aliases: `[M{idx} | {YYYY-MM-DD} | {mm:ss}]` with delimiter-safe body/meta.

All modes lock `enable_thinking=False` and share a consistent non-conversational header.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import re
from typing import Any, Callable, Optional, Sequence, TypeVar

T = TypeVar("T")

ENABLE_THINKING: bool = False
TITLE_SHORT_TOKEN_LIMIT: int = 32_000
RAG_MAX_CHUNKS: int = 8
RAG_MAX_TOKENS: int = 14_000
LEDGER_MAX_TOKENS: int = 220

# Consistent non-conversational header shared across all 3 modes.
NON_CONVERSATIONAL_HEADER: str = (
    "[系統模式: 會議資訊處理｜非對話模式｜禁止開場白、客套與思考過程]\n"
)

# Exact v8 Master Plan v1.4 task suffixes
TITLE_SUFFIX: str = (
    "\n[任務: 全場會議標題 — 僅輸出一行不超過20字純文字標題，不含時間碼或#號]"
)
SUMMARY_BRIEF_500_SUFFIX: str = "\n[任務: 精簡執行簡報500字]"
RAG_QA_SUFFIX_TEMPLATE: str = (
    "\n[問題]\n{query}\n"
    "[任務: 跨會議問答 — 僅依據上方會議片段回答，每項陳述附上來源引用 "
    "[M編號 | YYYY-MM-DD | mm:ss]；若片段未提及、資訊不足、無法確認或內容矛盾，"
    "請明確標示「未提及」、「資訊不足」、「無法確認」或「矛盾」，"
    "切勿推測或引用無關來源，禁止輸出 ## 標題]"
)

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_TS_ANY_RE = re.compile(r"[\[［]\s*\d{1,2}:\d{2}(?::\d{2})?(?:\s*[,，]\s*\d{1,2}:\d{2}(?::\d{2})?)*\s*[\]］]")
_HEADING_PREFIX_RE = re.compile(r"(?m)^[ \t]*#{1,6}[ \t]*")
_INLINE_HASHES_RE = re.compile(r"#{2,}")


def estimate_tokens(text: str) -> int:
    """Fast deterministic CPU token estimator (matches v8_scrub_and_seal)."""
    if not text:
        return 0
    cjk = len(_CJK_RE.findall(text))
    non_cjk = len(text) - cjk
    return cjk + math.ceil(non_cjk / 3.5)


@dataclass
class RAGChunk:
    """Ranked meeting retrieval chunk for RAG_QA."""

    text: str
    date: str
    timestamp: str
    alias_idx: Optional[int] = None
    meeting_id: Optional[str] = None
    score: Optional[float] = None


@dataclass
class PromptSpec:
    """Structured prompt output for v8 3-mode inference and C++ hot-KV rewind."""

    mode: str
    prompt: str
    prefix_len: int
    suffix: str
    enable_thinking: bool = False
    chat_template_kwargs: dict[str, Any] = field(default_factory=lambda: {"enable_thinking": False})
    estimated_tokens: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Strictly lock enable_thinking=False
        self.enable_thinking = False
        self.chat_template_kwargs = {"enable_thinking": False}

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_chat_payload(
        self,
        model: str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """Build an OpenAI-compatible chat/completions payload with thinking disabled."""
        return {
            "model": model,
            "messages": [{"role": "user", "content": self.prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }


def build_shared_transcript_prefix(transcript: str) -> str:
    """Construct the canonical `[Shared Transcript 0..N]` prefix shared by TITLE and SUMMARY_BRIEF_500."""
    body = transcript.strip()
    return f"{NON_CONVERSATIONAL_HEADER}[逐字稿]\n{body}"


def strip_headings_and_timestamps(text: str) -> str:
    """Strip markdown `##` headings and `[mm:ss]` / `[H:MM:SS]` timestamps from merged [L_final + Briefs]."""
    cleaned = _HEADING_PREFIX_RE.sub("", text)
    cleaned = _INLINE_HASHES_RE.sub("", cleaned)
    cleaned = _TS_ANY_RE.sub("", cleaned)
    # Collapse redundant spaces on each line while preserving paragraph structure
    lines = [re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in cleaned.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def build_title_prompt(
    transcript: str,
    *,
    token_counter: Optional[Callable[[str], int]] = None,
) -> PromptSpec:
    """Build `<= 32k` suffix-scoped `TITLE` prompt sharing exact `[0..prefix_len]` KV prefix."""
    counter = token_counter or estimate_tokens
    shared_prefix = build_shared_transcript_prefix(transcript)
    prefix_len = len(shared_prefix)
    prompt = shared_prefix + TITLE_SUFFIX
    return PromptSpec(
        mode="TITLE",
        prompt=prompt,
        prefix_len=prefix_len,
        suffix=TITLE_SUFFIX,
        enable_thinking=False,
        estimated_tokens=counter(prompt),
        metadata={"path": "short_le_32k", "shared_prefix_chars": prefix_len},
    )


def build_title_prompt_long(
    l_final: str,
    briefs: Sequence[str],
    *,
    token_counter: Optional[Callable[[str], int]] = None,
) -> PromptSpec:
    """Build `> 32k` `TITLE` prompt from merged `[L_final + Briefs]` with `##` and timestamps stripped."""
    counter = token_counter or estimate_tokens
    merged_sections: list[str] = []
    if l_final and l_final.strip():
        merged_sections.append(strip_headings_and_timestamps(l_final))
    for b in briefs:
        if b and b.strip():
            merged_sections.append(strip_headings_and_timestamps(b))
    cleaned_body = "\n\n".join(s for s in merged_sections if s)
    prefix = f"{NON_CONVERSATIONAL_HEADER}[會議摘要彙整]\n{cleaned_body}"
    prefix_len = len(prefix)
    prompt = prefix + TITLE_SUFFIX
    return PromptSpec(
        mode="TITLE",
        prompt=prompt,
        prefix_len=prefix_len,
        suffix=TITLE_SUFFIX,
        enable_thinking=False,
        estimated_tokens=counter(prompt),
        metadata={
            "path": "long_gt_32k",
            "brief_count": len(briefs),
            "stripped_headings_and_timestamps": True,
        },
    )


def build_summary_brief_prompt(
    transcript: str,
    *,
    ledger_text: Optional[str] = None,
    ledger_index: Optional[int] = None,
    ledger_max_tokens: int = LEDGER_MAX_TOKENS,
    token_counter: Optional[Callable[[str], int]] = None,
) -> PromptSpec:
    """Build `SUMMARY_BRIEF_500` prompt with exact `[Shared Transcript 0..N]` prefix and optional ledger."""
    counter = token_counter or estimate_tokens
    shared_prefix = build_shared_transcript_prefix(transcript)
    prefix_len = len(shared_prefix)

    ledger_block = ""
    ledger_id: Optional[str] = None
    ledger_tokens = 0
    if ledger_text is not None and ledger_text.strip():
        k = 0 if ledger_index is None else int(ledger_index)
        ledger_id = f"L_{k}"
        tag = f"[前段摘要備忘 L_{k}]"
        raw_block = f"\n{tag}\n{ledger_text.strip()}"
        ledger_tokens = counter(raw_block.strip())
        if ledger_tokens > ledger_max_tokens:
            raise ValueError(
                f"Ledger {ledger_id} exceeds {ledger_max_tokens}-token budget ({ledger_tokens} tokens)"
            )
        ledger_block = raw_block

    full_suffix = ledger_block + SUMMARY_BRIEF_500_SUFFIX
    prompt = shared_prefix + full_suffix
    return PromptSpec(
        mode="SUMMARY_BRIEF_500",
        prompt=prompt,
        prefix_len=prefix_len,
        suffix=full_suffix,
        enable_thinking=False,
        estimated_tokens=counter(prompt),
        metadata={
            "shared_prefix_chars": prefix_len,
            "ledger_id": ledger_id,
            "ledger_tokens": ledger_tokens,
        },
    )


def reverse_u_order(ranked_chunks: Sequence[T], max_chunks: int = RAG_MAX_CHUNKS) -> list[T]:
    """Reorder ranked chunks [R1, R2, R3, R4, ..., Rk] -> [R1, R3, R5, ..., R6, R4, R2].

    Places highest-ranked R1 at the start and second-highest R2 at the end (K <= max_chunks).
    """
    capped = list(ranked_chunks[:max_chunks])
    left = capped[0::2]   # R1, R3, R5, R7
    right = capped[1::2]  # R2, R4, R6, R8
    right.reverse()       # R8, R6, R4, R2
    return left + right


def _sanitize_header_field(value: str) -> str:
    """Remove bracket/pipe delimiters from metadata fields so citation header syntax stays clean."""
    cleaned = value.replace("[", "").replace("]", "").replace("|", "/").strip()
    return re.sub(r"\s+", " ", cleaned)


def _sanitize_chunk_body(text: str) -> str:
    """Keep chunk text clean without stray citation-alias collisions or markdown headings."""
    cleaned = _HEADING_PREFIX_RE.sub("", text.strip())
    # Neutralize accidental pipe-bracket patterns like [M1 | ...] inside raw chunk text
    cleaned = re.sub(r"\[M\d+\s*\|[^\]]*\]", "", cleaned)
    return cleaned.strip()


def format_rag_chunk(chunk: RAGChunk, alias_idx: int) -> tuple[str, str]:
    """Format a chunk with short citation alias `[M{idx} | {YYYY-MM-DD} | {mm:ss}]`."""
    date_clean = _sanitize_header_field(chunk.date)
    ts_clean = _sanitize_header_field(chunk.timestamp)
    alias_header = f"[M{alias_idx} | {date_clean} | {ts_clean}]"
    body = _sanitize_chunk_body(chunk.text)
    return alias_header, f"{alias_header}\n{body}"


def build_rag_qa_prompt(
    query: str,
    ranked_chunks: Sequence[RAGChunk | dict[str, Any]],
    *,
    max_chunks: int = RAG_MAX_CHUNKS,
    max_tokens: int = RAG_MAX_TOKENS,
    token_counter: Optional[Callable[[str], int]] = None,
) -> PromptSpec:
    """Build `RAG_QA` prompt with Query-Sandwich, Reverse-U chunk ordering, and short aliases.

    - Query-Sandwich: places `query` BOTH before chunks and after chunks with explicit
      citation & calibrated abstention instructions.
    - Enforces K <= 8 (or `max_chunks` <= 8) and total prompt <= `max_tokens` (14k default).
    - Assigns sequential short aliases M1..Mk by original rank (1..K), then places chunks in
      Reverse-U order `[R1, R3, R5, ..., R6, R4, R2]`.
    """
    counter = token_counter or estimate_tokens
    effective_max_chunks = min(max_chunks, RAG_MAX_CHUNKS)
    q_clean = query.strip()
    if not q_clean:
        raise ValueError("RAG_QA query must be non-empty")

    # Normalize chunks into RAGChunk with rank-based alias_idx (1..K)
    normalized: list[tuple[int, RAGChunk]] = []
    for rank_idx, ch in enumerate(ranked_chunks[:effective_max_chunks], start=1):
        if isinstance(ch, RAGChunk):
            alias_idx = ch.alias_idx if ch.alias_idx is not None else rank_idx
            normalized.append((alias_idx, ch))
        elif isinstance(ch, dict):
            alias_idx = int(ch.get("alias_idx", rank_idx))
            normalized.append(
                (
                    alias_idx,
                    RAGChunk(
                        text=str(ch["text"]),
                        date=str(ch.get("date", "unknown-date")),
                        timestamp=str(ch.get("timestamp", "00:00")),
                        alias_idx=alias_idx,
                        meeting_id=ch.get("meeting_id"),
                        score=ch.get("score"),
                    ),
                )
            )
        else:
            raise TypeError(f"Unsupported chunk type: {type(ch).__name__}")

    top_block = f"{NON_CONVERSATIONAL_HEADER}[問題]\n{q_clean}\n[檢索會議片段]\n"
    bottom_suffix = RAG_QA_SUFFIX_TEMPLATE.format(query=q_clean)
    base_tokens = counter(top_block + bottom_suffix)

    # Greedily keep highest-ranked chunks that fit within max_tokens (<= 14k)
    selected_ranked: list[tuple[int, str, str]] = []
    used_tokens = base_tokens
    for alias_idx, chunk in normalized:
        alias_header, formatted = format_rag_chunk(chunk, alias_idx)
        chunk_toks = counter(formatted + "\n\n")
        if used_tokens + chunk_toks <= max_tokens:
            selected_ranked.append((alias_idx, alias_header, formatted))
            used_tokens += chunk_toks
        else:
            # Stop or skip overly long lower-ranked chunk; preserve rank priority
            continue

    # Apply Reverse-U ordering on selected ranked chunks
    ordered = reverse_u_order(selected_ranked, max_chunks=effective_max_chunks)
    chunks_body = "\n\n".join(fmt for _, _, fmt in ordered)

    prefix = top_block + chunks_body
    prefix_len = len(prefix)
    prompt = prefix + bottom_suffix

    return PromptSpec(
        mode="RAG_QA",
        prompt=prompt,
        prefix_len=prefix_len,
        suffix=bottom_suffix,
        enable_thinking=False,
        estimated_tokens=counter(prompt),
        metadata={
            "query": q_clean,
            "query_sandwich": True,
            "chunk_count": len(ordered),
            "chunk_order": [f"M{idx}" for idx, _, _ in ordered],
            "aliases": [hdr for _, hdr, _ in ordered],
            "max_tokens": max_tokens,
        },
    )
