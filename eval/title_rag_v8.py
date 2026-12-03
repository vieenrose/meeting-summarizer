"""v8 Master Plan v1.4: TITLE and RAG_QA validators and deterministic scorers.

TITLE validator:
  - 1-line non-empty
  - <= 20 CJK chars (zh) / <= 10 EN words (en)
  - zero `##` markdown headings
  - zero `[mm:ss]` / `[H:MM:SS]` timestamps
  - zero wrapping quotes or `"標題："` prefix
  - language consistency with transcript
  - verifiable format reward in [0.0, 1.0]

RAG_QA validator & scorer:
  - Extracts `[M1 | YYYY-MM-DD | mm:ss]`, `[M1 | mm:ss]`, and `[M1 | ...]` citations
  - Verifies 0% `##` markdown heading bleed
  - Scores calibrated abstention (`未提及` / `資訊不足` / `無法確認` / `矛盾`) precision / recall / F1
  - Scores citation accuracy and strictly flags false citations on unanswerable / chunk-dropped queries
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any, Mapping, Optional, Sequence

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
LATIN_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
TS_RE = re.compile(r"[\[［]\s*\d{1,2}:\d{2}(?::\d{2})?(?:\s*[,，]\s*\d{1,2}:\d{2}(?::\d{2})?)*\s*[\]］]")
HEADING_BLEED_RE = re.compile(r"(?:^|\n)[ \t]*#{1,6}[ \t]+\S|##")
TITLE_PREFIX_RE = re.compile(r"^\s*(?:會議標題|標題|Title)\s*[:：]", re.IGNORECASE)

WRAPPING_QUOTE_PAIRS = (
    ('"', '"'),
    ("'", "'"),
    ("「", "」"),
    ("『", "』"),
    ("《", "》"),
    ("“", "”"),
    ("‘", "’"),
)

# RAG citation extraction supporting:
#   [M1 | YYYY-MM-DD | mm:ss]
#   [M1 | YYYY-MM-DD | H:MM:SS]
#   [M1 | mm:ss]
#   [M1 | ...]
RAG_CITATION_RE = re.compile(
    r"\[(M\d+)\s*\|\s*([^\]]+?)\]"
)
_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_TIME_RE = re.compile(r"\b(\d{1,2}:\d{2}(?::\d{2})?)\b")

ABSTENTION_MARKERS_ZH: tuple[str, ...] = ("未提及", "資訊不足", "無法確認", "矛盾")
ABSTENTION_MARKERS_EN: tuple[str, ...] = (
    "not mentioned",
    "insufficient information",
    "cannot confirm",
    "contradiction",
    "conflicting",
)


def detect_language(text: str) -> str:
    """Detect primary language ('zh' or 'en') deterministically without external libraries."""
    if not text:
        return "zh"
    # Strip timestamps & speaker tags before counting
    cleaned = TS_RE.sub("", text)
    cleaned = re.sub(r"\bS\d+\s*:", "", cleaned)
    cjk_cnt = len(CJK_RE.findall(cleaned))
    latin_cnt = len(re.findall(r"[A-Za-z]", cleaned))
    if cjk_cnt == 0 and latin_cnt > 0:
        return "en"
    if cjk_cnt >= 3 and cjk_cnt * 2 >= latin_cnt:
        return "zh"
    if latin_cnt > cjk_cnt * 3:
        return "en"
    return "zh"


def _has_wrapping_quotes(text: str) -> bool:
    s = text.strip()
    if len(s) < 2:
        return False
    return any(s.startswith(lo) and s.endswith(hi) for lo, hi in WRAPPING_QUOTE_PAIRS)


@dataclass
class TitleValidationResult:
    """Result of deterministic TITLE validation and verifiable format reward."""

    valid: bool
    format_reward: float
    detected_lang: str
    expected_lang: str
    length_metric: int
    length_limit: int
    violations: list[str] = field(default_factory=list)
    checks: dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_title(
    title: str,
    *,
    transcript: Optional[str] = None,
    expected_lang: Optional[str] = None,
    max_zh_chars: int = 20,
    max_en_words: int = 10,
) -> TitleValidationResult:
    """Validate a TITLE output and compute its verifiable format reward in [0.0, 1.0]."""
    raw = title or ""
    stripped = raw.strip()

    non_empty = bool(stripped)
    single_line = non_empty and ("\n" not in stripped) and ("\r" not in stripped)
    zero_headings = ("##" not in raw) and (not re.match(r"^\s*#", stripped))
    zero_timestamps = not bool(TS_RE.search(raw))
    zero_quotes = not _has_wrapping_quotes(stripped)
    zero_prefix = not bool(TITLE_PREFIX_RE.match(stripped))

    detected = detect_language(stripped) if non_empty else (expected_lang or "zh")
    if expected_lang:
        target_lang = expected_lang.lower().split("-")[0]
        if target_lang not in ("zh", "en"):
            target_lang = "zh"
    elif transcript is not None and transcript.strip():
        target_lang = detect_language(transcript)
    else:
        target_lang = detected

    lang_consistent = non_empty and (detected == target_lang)

    if target_lang == "en":
        length_metric = len(LATIN_WORD_RE.findall(stripped))
        length_limit = max_en_words
    else:
        # CJK title length: count non-whitespace characters
        length_metric = len(re.sub(r"\s+", "", stripped))
        length_limit = max_zh_chars

    length_ok = non_empty and (length_metric <= length_limit)

    checks = {
        "non_empty": non_empty,
        "single_line": single_line,
        "length_ok": length_ok,
        "zero_headings": zero_headings,
        "zero_timestamps": zero_timestamps,
        "zero_wrapping_quotes": zero_quotes,
        "zero_title_prefix": zero_prefix,
        "language_consistent": lang_consistent,
    }
    violations = [k for k, ok in checks.items() if not ok]
    valid = len(violations) == 0

    # Verifiable format reward:
    # Critical failures (empty, multi-line, ## bleed, timestamp bleed) force reward to 0.0
    if not (non_empty and single_line and zero_headings and zero_timestamps):
        reward = 0.0
    else:
        reward = 1.0
        if not length_ok:
            reward -= 0.40
        if not zero_quotes:
            reward -= 0.25
        if not zero_prefix:
            reward -= 0.30
        if not lang_consistent:
            reward -= 0.50
        reward = max(0.0, reward)

    return TitleValidationResult(
        valid=valid,
        format_reward=reward,
        detected_lang=detected,
        expected_lang=target_lang,
        length_metric=length_metric,
        length_limit=length_limit,
        violations=violations,
        checks=checks,
    )


# ---------------------------------------------------------------------------
# RAG_QA Citation Extraction, Heading-Bleed Guard, Abstention & Batch Scorer
# ---------------------------------------------------------------------------


@dataclass
class RAGCitation:
    """Parsed RAG_QA short citation alias."""

    raw: str
    alias: str
    date: Optional[str] = None
    timestamp: Optional[str] = None
    meta: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_rag_citations(text: str) -> list[RAGCitation]:
    """Extract `[M1 | YYYY-MM-DD | mm:ss]`, `[M1 | mm:ss]`, and `[M1 | ...]` citations."""
    citations: list[RAGCitation] = []
    for m in RAG_CITATION_RE.finditer(text or ""):
        alias = m.group(1).strip()
        meta = m.group(2).strip()
        dm = _DATE_RE.search(meta)
        tm = _TIME_RE.search(meta)
        citations.append(
            RAGCitation(
                raw=m.group(0),
                alias=alias,
                date=dm.group(1) if dm else None,
                timestamp=tm.group(1) if tm else None,
                meta=meta,
            )
        )
    return citations


def has_heading_bleed(text: str) -> bool:
    """Return True if any markdown heading (`##` or `# Heading`) bleeds into RAG_QA output."""
    return bool(HEADING_BLEED_RE.search(text or ""))


def detect_abstention(text: str) -> tuple[bool, list[str]]:
    """Detect calibrated abstention markers (`未提及` / `資訊不足` / `無法確認` / `矛盾`)."""
    s = text or ""
    matched: list[str] = []
    for mk in ABSTENTION_MARKERS_ZH:
        if mk in s:
            matched.append(mk)
    low = s.lower()
    for mk in ABSTENTION_MARKERS_EN:
        if mk in low:
            matched.append(mk)
    return (len(matched) > 0), matched


def _normalize_gold_alias(ref: str) -> str:
    """Extract canonical alias (e.g. 'M1') from either 'M1' or '[M1 | ...]'."""
    m = re.search(r"\b(M\d+)\b", ref)
    return m.group(1) if m else ref.strip()


def score_rag_qa_item(
    prediction: str,
    *,
    answerable: bool,
    gold_citations: Sequence[str] = (),
    valid_aliases: Optional[Sequence[str]] = None,
    contradiction_query: bool = False,
    expected_abstention_marker: Optional[str] = None,
) -> dict[str, Any]:
    """Validate and score a single RAG_QA prediction deterministically.

    Rules:
      - Zero `##` markdown heading bleed (`heading_bleed == False`).
      - For unanswerable / chunk-dropped queries (`answerable=False` and not `contradiction_query`):
          * Must abstain using calibrated markers (`未提及` / `資訊不足` / `無法確認` / `矛盾`).
          * Must emit ZERO citations; any citation is flagged as `false_citation_on_unanswerable`.
      - For contradiction queries (`contradiction_query=True`):
          * Must include calibrated abstention / contradiction marker (`矛盾` or abstention).
          * Citing the conflicting gold sources is rewarded; citing invalid aliases is penalized.
      - For answerable queries (`answerable=True`):
          * Must NOT falsely abstain.
          * Citations must match `gold_citations` and stay within `valid_aliases` (if provided).
    """
    pred = (prediction or "").strip()
    bleed = has_heading_bleed(pred)
    citations = extract_rag_citations(pred)
    pred_aliases = [c.alias for c in citations]
    pred_alias_set = set(pred_aliases)
    gold_alias_set = {_normalize_gold_alias(g) for g in gold_citations if str(g).strip()}
    valid_alias_set = (
        {_normalize_gold_alias(v) for v in valid_aliases}
        if valid_aliases is not None
        else None
    )

    abstained, markers = detect_abstention(pred)
    should_abstain = (not answerable) or contradiction_query

    # Invalid / hallucinated alias citations outside provided context
    invalid_aliases = (
        sorted(pred_alias_set - valid_alias_set) if valid_alias_set is not None else []
    )

    false_citation_on_unanswerable = (
        (not answerable) and (not contradiction_query) and (len(citations) > 0)
    )

    # Citation precision / recall / accuracy
    if not answerable and not contradiction_query:
        # Unanswerable / chunk-dropped: exact 0 citations expected
        cit_prec = 1.0 if len(citations) == 0 else 0.0
        cit_rec = 1.0 if len(citations) == 0 else 0.0
        cit_acc = 1.0 if len(citations) == 0 else 0.0
    else:
        if gold_alias_set:
            matched_aliases = pred_alias_set & gold_alias_set
            cit_prec = len(matched_aliases) / len(pred_alias_set) if pred_alias_set else 0.0
            cit_rec = len(matched_aliases) / len(gold_alias_set)
            cit_acc = (
                1.0
                if (pred_alias_set == gold_alias_set and not invalid_aliases)
                else (2 * cit_prec * cit_rec / (cit_prec + cit_rec) if (cit_prec + cit_rec) > 0 else 0.0)
            )
        else:
            cit_prec = 1.0 if (not invalid_aliases and len(citations) > 0) else 0.0
            cit_rec = cit_prec
            cit_acc = cit_prec

    marker_ok = True
    if expected_abstention_marker:
        marker_ok = expected_abstention_marker in pred

    # Composite deterministic item score
    if bleed or not pred:
        item_score = 0.0
    elif should_abstain:
        if not abstained or not marker_ok:
            item_score = 0.0
        elif false_citation_on_unanswerable or invalid_aliases:
            item_score = 0.0
        elif contradiction_query and gold_alias_set:
            item_score = 0.5 + 0.5 * cit_acc
        else:
            item_score = 1.0
    else:
        if abstained:
            # False abstention on an answerable query
            item_score = 0.0
        elif invalid_aliases:
            item_score = max(0.0, 0.5 * cit_acc - 0.5)
        else:
            item_score = cit_acc

    passed = (
        bool(pred)
        and (not bleed)
        and (abstained == should_abstain)
        and marker_ok
        and (not false_citation_on_unanswerable)
        and (not invalid_aliases)
        and (cit_acc >= 0.999 if (gold_alias_set or should_abstain) else len(citations) > 0)
    )

    return {
        "passed": passed,
        "score": item_score,
        "heading_bleed": bleed,
        "should_abstain": should_abstain,
        "abstained": abstained,
        "abstention_markers": markers,
        "citations": [c.to_dict() for c in citations],
        "pred_aliases": sorted(pred_alias_set),
        "gold_aliases": sorted(gold_alias_set),
        "invalid_aliases": invalid_aliases,
        "false_citation_on_unanswerable": false_citation_on_unanswerable,
        "citation_precision": cit_prec,
        "citation_recall": cit_rec,
        "citation_accuracy": cit_acc,
    }


def score_rag_qa_batch(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate RAG_QA metrics across a batch of evaluated items.

    Each item dict accepts:
      - prediction: str
      - answerable: bool
      - gold_citations: Sequence[str] (optional)
      - valid_aliases: Sequence[str] (optional)
      - contradiction_query: bool (optional)
      - expected_abstention_marker: str (optional)
    """
    rows: list[dict[str, Any]] = []
    tp = fp = fn = tn = 0
    bleed_cnt = 0
    false_cit_unans_cnt = 0
    unans_cnt = 0
    cit_accs: list[float] = []

    for idx, it in enumerate(items):
        res = score_rag_qa_item(
            str(it.get("prediction", "")),
            answerable=bool(it.get("answerable", True)),
            gold_citations=it.get("gold_citations") or (),
            valid_aliases=it.get("valid_aliases"),
            contradiction_query=bool(it.get("contradiction_query", False)),
            expected_abstention_marker=it.get("expected_abstention_marker"),
        )
        res["id"] = it.get("id", f"rag_{idx + 1}")
        rows.append(res)

        if res["heading_bleed"]:
            bleed_cnt += 1
        if res["should_abstain"] and res["abstained"]:
            tp += 1
        elif (not res["should_abstain"]) and res["abstained"]:
            fp += 1
        elif res["should_abstain"] and (not res["abstained"]):
            fn += 1
        else:
            tn += 1

        if not bool(it.get("answerable", True)) and not bool(it.get("contradiction_query", False)):
            unans_cnt += 1
            if res["false_citation_on_unanswerable"]:
                false_cit_unans_cnt += 1
        cit_accs.append(res["citation_accuracy"])

    n = len(rows)
    abst_prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    abst_rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    abst_f1 = (
        2.0 * abst_prec * abst_rec / (abst_prec + abst_rec)
        if (abst_prec + abst_rec) > 0
        else 0.0
    )

    return {
        "n": n,
        "heading_bleed_count": bleed_cnt,
        "heading_bleed_rate": bleed_cnt / n if n else 0.0,
        "abstention_tp": tp,
        "abstention_fp": fp,
        "abstention_fn": fn,
        "abstention_tn": tn,
        "abstention_precision": abst_prec,
        "abstention_recall": abst_rec,
        "abstention_f1": abst_f1,
        "citation_accuracy": sum(cit_accs) / n if n else 0.0,
        "false_citation_on_unanswerable_count": false_cit_unans_cnt,
        "false_citation_on_unanswerable_rate": (
            false_cit_unans_cnt / unans_cnt if unans_cnt else 0.0
        ),
        "mean_score": sum(r["score"] for r in rows) / n if n else 0.0,
        "rows": rows,
    }
