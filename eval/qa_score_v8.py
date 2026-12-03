"""v8 Master Plan v1.4: SUMMARY_BRIEF_500 compliance validator and composite reward scorer.

Compliance rules:
  - CIT-stripped length <= 500c (hard cap), <= 485c (RL safe cap)
  - 1 <= t <= 3 markdown `##` headings
  - Rejects pre-citation whitespace (` [mm:ss]`)
  - Rejects comma-joined timestamps (`[30:52, 31:04]`)
  - Rejects trailing lists (NL) and pseudo-bullets (`【】`, `- `, `1.`)
  - Rejects > 6 timestamps or < 60s spacing outside same-sentence contrast
  - Rejects > 3 commas per `。`

Composite reward (v1.4):
  R = 0.40 * TW_d3
    + 0.25 * PA_F1
    + 0.20 * Nav_HR@5
    + 0.15 * R_zh
    + Abs_Hydrogen_penalty(E_sev)
    + length_floor_penalty(stripped_chars, C_min)
    + compliance_penalty
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any, Mapping, Optional, Sequence

# Caps & constants
BRIEF_HARD_CHAR_CAP = 500
BRIEF_RL_SAFE_CHAR_CAP = 485
MAX_TIMESTAMPS = 6
MIN_TIMESTAMP_SPACING_S = 60
MAX_COMMAS_PER_SENTENCE = 3
TRAP_FALSE_THRESHOLD = 0.02

# Regexes
SINGLE_TS_RE = re.compile(r"\[(\d{1,2}:\d{2}(?::\d{2})?)\]")
ANY_TS_BRACKET_RE = re.compile(
    r"[\[［]\d{1,2}:\d{2}(?::\d{2})?(?:\s*[,，、]\s*\d{1,2}:\d{2}(?::\d{2})?)*[\]］]"
)
PRE_CITE_WS_RE = re.compile(r"[ \t\u3000]+[\[［]\d{1,2}:\d{2}(?::\d{2})?")
COMMA_JOINED_TS_RE = re.compile(
    r"[\[［]\s*\d{1,2}:\d{2}(?::\d{2})?\s*[,，、]\s*\d{1,2}:\d{2}(?::\d{2})?(?:\s*[,，、]\s*\d{1,2}:\d{2}(?::\d{2})?)*\s*[\]］]"
)
H2_LINE_RE = re.compile(r"^[ \t]*##[ \t]+(.+?)\s*$")
ANY_HEADING_LINE_RE = re.compile(r"^[ \t]*(#{1,6})[ \t]+(.+?)\s*$")

PSEUDO_BRACKET_RE = re.compile(r"【[^】]{1,24}】")
BULLET_LINE_RE = re.compile(r"^[ \t]*(?:[-*•・]|[0-9]{1,2}[\.、\)])\s+")
TRAILING_LIST_HEADING_RE = re.compile(
    r"^[ \t]*##[ \t]*(?:決定|決議|待辦|待辦事項|行動項目|後續事項|重點清單|結論清單|Action Items?|Next Steps?)\s*$",
    re.IGNORECASE,
)

CONTRAST_MARKERS = ("惟", "但", "然而", "不過", "反之", "相對", "改為", "轉而", "whereas", "however", "but")
CONNECTIVES_RE = re.compile(r"(惟|但|因|遂)")
ANAPHORA_MARKERS = ("其", "該", "此", "前者", "後者", "該案", "該部", "該署", "同案")

_STOP_BIGRAMS = frozenset(
    {
        "我們", "目前", "因為", "但是", "因此", "所以", "認為", "表示", "提出", "討論",
        "建議", "決定", "部分", "相關", "問題", "進行", "已經", "沒有", "可以", "需要",
        "如果", "以及", "對於", "其中", "同時", "此外", "針對", "關於", "是否", "要求",
        "說明", "指出", "強調", "同意", "通過", "保留", "方式", "會議", "會中", "本次",
    }
)


def parse_timestamp_seconds(ts: str) -> int:
    """Convert 'm:ss', 'mm:ss', or 'H:MM:SS' into integer seconds."""
    parts = [int(p) for p in ts.strip().split(":")]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    raise ValueError(f"Invalid timestamp format: {ts!r}")


def strip_citations_and_format(text: str) -> str:
    """Return CIT-stripped non-whitespace prose content (excluding heading markers & citations)."""
    no_cit = ANY_TS_BRACKET_RE.sub("", text)
    lines = []
    for ln in no_cit.splitlines():
        s = ln.strip()
        if not s:
            continue
        m = H2_LINE_RE.match(s)
        if m:
            lines.append(m.group(1).strip())
        else:
            lines.append(s)
    joined = "".join(lines)
    return re.sub(r"\s+", "", joined)


def _extract_prose_sentences(text: str) -> list[str]:
    """Extract prose body sentences (excluding `##` heading lines), preserving timestamps for mapping."""
    body_lines = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s or ANY_HEADING_LINE_RE.match(s):
            continue
        body_lines.append(s)
    body = "\n".join(body_lines)
    if not body:
        return []
    raw_sents = re.split(r"(?<=[。！？])|\n+", body)
    return [s.strip() for s in raw_sents if s.strip()]


@dataclass
class ComplianceResult:
    """Detailed compliance check result for SUMMARY_BRIEF_500."""

    compliant: bool
    rl_safe: bool
    stripped_chars: int
    heading_count: int
    timestamp_count: int
    spacing_ok: bool
    has_pseudo_bullets: bool
    has_trailing_list: bool
    has_pre_citation_whitespace: bool
    has_comma_joined_timestamps: bool
    max_commas_per_sentence: int
    violations: list[str] = field(default_factory=list)
    timestamps_s: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_brief_compliance(text: str) -> ComplianceResult:
    """Validate SUMMARY_BRIEF_500 against all v8 Master Plan v1.4 compliance rules."""
    violations: list[str] = []
    stripped_chars = len(strip_citations_and_format(text))

    if stripped_chars > BRIEF_HARD_CHAR_CAP:
        violations.append("over_500c")
    rl_safe_len = stripped_chars <= BRIEF_RL_SAFE_CHAR_CAP

    lines = [ln for ln in text.splitlines() if ln.strip()]
    h2_count = 0
    bad_heading_level = False
    for ln in lines:
        m = ANY_HEADING_LINE_RE.match(ln)
        if m:
            if len(m.group(1)) == 2:
                h2_count += 1
            else:
                bad_heading_level = True

    if bad_heading_level or not (1 <= h2_count <= 3):
        violations.append("invalid_heading_count")

    has_pre_ws = bool(PRE_CITE_WS_RE.search(text))
    if has_pre_ws:
        violations.append("pre_citation_whitespace")

    has_comma_joined = bool(COMMA_JOINED_TS_RE.search(text))
    if has_comma_joined:
        violations.append("comma_joined_timestamps")

    # Pseudo-bullets: 【...】 or bullet/numbered list lines (`- `, `1.`)
    has_pseudo_brackets = bool(PSEUDO_BRACKET_RE.search(text))
    bullet_indices = [idx for idx, ln in enumerate(lines) if BULLET_LINE_RE.match(ln)]
    has_pseudo = has_pseudo_brackets or bool(bullet_indices)
    if has_pseudo:
        violations.append("pseudo_bullets")

    # Trailing list (NL): trailing bullet/numbered lines at end of brief OR trailing decision/action list heading
    has_trailing_list = False
    if lines:
        if BULLET_LINE_RE.match(lines[-1]):
            has_trailing_list = True
        for ln in lines:
            if TRAILING_LIST_HEADING_RE.match(ln):
                has_trailing_list = True
                break
    if has_trailing_list:
        violations.append("trailing_list")

    # Extract timestamps per sentence to verify <= 6 count and >= 60s spacing (with same-sentence contrast exception)
    sentences = _extract_prose_sentences(text)
    ts_records: list[tuple[int, int, str]] = []  # (seconds, sent_idx, sent_text)
    for s_idx, sent in enumerate(sentences):
        for m in SINGLE_TS_RE.finditer(sent):
            ts_records.append((parse_timestamp_seconds(m.group(1)), s_idx, sent))
    # Also catch any timestamps inside heading lines (shouldn't happen, still counts)
    for ln in lines:
        if ANY_HEADING_LINE_RE.match(ln):
            for m in SINGLE_TS_RE.finditer(ln):
                ts_records.append((parse_timestamp_seconds(m.group(1)), -1, ln))

    ts_count = len(ts_records)
    if has_comma_joined:
        # Comma-joined timestamps also violate single-citation format
        for m in COMMA_JOINED_TS_RE.finditer(text):
            inner_ts = re.findall(r"\d{1,2}:\d{2}(?::\d{2})?", m.group(0))
            ts_count += len(inner_ts)

    if ts_count > MAX_TIMESTAMPS:
        violations.append("too_many_timestamps")

    spacing_ok = not has_comma_joined
    if spacing_ok and len(ts_records) >= 2:
        sorted_ts = sorted(ts_records, key=lambda x: x[0])
        for (t1, s1, txt1), (t2, s2, _) in zip(sorted_ts, sorted_ts[1:]):
            if abs(t2 - t1) < MIN_TIMESTAMP_SPACING_S:
                same_sentence_contrast = (
                    s1 >= 0
                    and s1 == s2
                    and any(mk in txt1 for mk in CONTRAST_MARKERS)
                )
                if not same_sentence_contrast:
                    spacing_ok = False
                    break
    if not spacing_ok:
        violations.append("timestamp_spacing_lt_60s")

    # Commas per `。`-terminated sentence (<= 3)
    max_commas = 0
    for sent in sentences:
        clean_sent = ANY_TS_BRACKET_RE.sub("", sent)
        if "。" in clean_sent or len(clean_sent) > 0:
            c_cnt = clean_sent.count("，") + clean_sent.count(",")
            if c_cnt > max_commas:
                max_commas = c_cnt
    if max_commas > MAX_COMMAS_PER_SENTENCE:
        violations.append("too_many_commas_per_sentence")

    compliant = len(violations) == 0
    rl_safe = compliant and rl_safe_len

    return ComplianceResult(
        compliant=compliant,
        rl_safe=rl_safe,
        stripped_chars=stripped_chars,
        heading_count=h2_count,
        timestamp_count=ts_count,
        spacing_ok=spacing_ok,
        has_pseudo_bullets=has_pseudo,
        has_trailing_list=has_trailing_list,
        has_pre_citation_whitespace=has_pre_ws,
        has_comma_joined_timestamps=has_comma_joined,
        max_commas_per_sentence=max_commas,
        violations=violations,
        timestamps_s=[t for t, _, _ in ts_records],
    )


# ---------------------------------------------------------------------------
# Component Scorers (v1.4)
# ---------------------------------------------------------------------------


def score_tw_d3(
    items: Sequence[Mapping[str, Any]],
    *,
    brief_text: str = "",
    trap_false_rate: Optional[float] = None,
) -> dict[str, Any]:
    """Score TW_d3 (weight 0.40).

    Rules:
      - Option F is strictly BANNED on Tier-1 items (0 credit + violation count).
      - Tier-2 Option F receives +0.45 strictly gated on `F_required_concept`.
      - Penalizes `trap_false > 0.02`.
    """
    if not items:
        tf = float(trap_false_rate or 0.0)
        trap_pen = max(0.0, (tf - TRAP_FALSE_THRESHOLD) * 2.0)
        return {
            "score": 0.0,
            "raw_score": 0.0,
            "trap_false": tf,
            "trap_penalty": trap_pen,
            "tier1_f_banned_count": 0,
            "tier2_f_awarded_count": 0,
            "tier2_f_rejected_count": 0,
            "answerable_count": 0,
        }

    credits: list[float] = []
    tier1_f_banned = 0
    tier2_f_awarded = 0
    tier2_f_rejected = 0
    trap_total = 0
    trap_false_cnt = 0

    for item in items:
        selected = str(item.get("selected", "E")).strip().upper()
        gold = str(item.get("gold", "")).strip().upper()
        tier = int(item.get("tier", 1))
        is_trap = bool(item.get("is_trap", False)) or gold == "E"

        if is_trap:
            trap_total += 1
            if selected != "E":
                trap_false_cnt += 1
            continue

        if selected == gold and gold in ("A", "B", "C", "D"):
            credits.append(1.0)
        elif selected == "F":
            if tier == 1:
                # Strictly BANNED on Tier-1 items
                tier1_f_banned += 1
                credits.append(0.0)
            else:
                # Tier-2 +0.45 strictly gated on F_required_concept
                req = item.get("F_required_concept", item.get("f_required_concept"))
                explicit_ok = item.get("f_concept_matched")
                if explicit_ok is not None:
                    concept_ok = bool(explicit_ok)
                elif isinstance(req, bool):
                    concept_ok = req
                elif isinstance(req, str) and req.strip():
                    concept_ok = req.strip() in brief_text
                elif isinstance(req, (list, tuple)) and req:
                    concept_ok = all(str(r).strip() in brief_text for r in req if str(r).strip())
                else:
                    concept_ok = False

                if concept_ok:
                    tier2_f_awarded += 1
                    credits.append(0.45)
                else:
                    tier2_f_rejected += 1
                    credits.append(0.0)
        else:
            credits.append(0.0)

    raw_score = sum(credits) / len(credits) if credits else 0.0
    computed_tf = (trap_false_cnt / trap_total) if trap_total > 0 else 0.0
    tf = float(trap_false_rate) if trap_false_rate is not None else computed_tf

    # Penalize trap_false > 0.02 and Tier-1 Option-F ban violations
    trap_penalty = max(0.0, (tf - TRAP_FALSE_THRESHOLD) * 2.0)
    tier1_f_penalty = 0.15 * tier1_f_banned / max(1, len(credits))
    final_score = max(0.0, min(1.0, raw_score - trap_penalty - tier1_f_penalty))

    return {
        "score": final_score,
        "raw_score": raw_score,
        "trap_false": tf,
        "trap_penalty": trap_penalty,
        "tier1_f_banned_count": tier1_f_banned,
        "tier2_f_awarded_count": tier2_f_awarded,
        "tier2_f_rejected_count": tier2_f_rejected,
        "answerable_count": len(credits),
    }


def score_pa_f1(
    pa_items: Sequence[Mapping[str, Any]],
    *,
    pred_count: Optional[int] = None,
) -> dict[str, Any]:
    """Score PA_F1 (weight 0.25): 0.50*Status_Owner + 0.30*Scope_Deadline + 0.20*Dissent_Condition."""
    if not pa_items:
        return {
            "score": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "item_scores": {},
            "status_owner_by_id": {},
        }

    item_scores: dict[str, float] = {}
    status_owner_by_id: dict[str, float] = {}

    for idx, item in enumerate(pa_items):
        item_id = str(item.get("id", f"PA{idx + 1}"))
        so = max(0.0, min(1.0, float(item.get("status_owner", item.get("Status_Owner", 0.0)))))
        sd = max(0.0, min(1.0, float(item.get("scope_deadline", item.get("Scope_Deadline", 0.0)))))
        dc = max(0.0, min(1.0, float(item.get("dissent_condition", item.get("Dissent_Condition", 0.0)))))
        s_k = 0.50 * so + 0.30 * sd + 0.20 * dc
        item_scores[item_id] = s_k
        status_owner_by_id[item_id] = so

    total_credit = sum(item_scores.values())
    recall = total_credit / len(pa_items)
    denom_p = len(pa_items) if pred_count is None else max(1, int(pred_count))
    precision = min(1.0, total_credit / denom_p)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "score": f1,
        "precision": precision,
        "recall": recall,
        "item_scores": item_scores,
        "status_owner_by_id": status_owner_by_id,
    }


def score_nav_hr5(
    brief_text: str,
    nav_targets: Sequence[Mapping[str, Any]],
    status_owner_by_id: Mapping[str, float],
    *,
    compliance: Optional[ComplianceResult] = None,
    top_k: int = 5,
    default_tolerance_s: int = 60,
) -> dict[str, Any]:
    """Score PA-coupled Nav_HR@5 (weight 0.20).

    Credit on item k is awarded IFF:
      1. Timestamp count <= 6 (and no comma-joined timestamps)
      2. >= 60s spacing rule satisfied (outside same-sentence contrast)
      3. Host clause citing item k's timestamp scores >= 0.5 Status_Owner on item k.
    """
    comp = compliance or validate_brief_compliance(brief_text)
    gate_ok = (
        comp.timestamp_count <= MAX_TIMESTAMPS
        and comp.spacing_ok
        and not comp.has_comma_joined_timestamps
    )

    targets = list(nav_targets[:top_k])
    if not targets:
        return {"score": 0.0, "hits": 0, "total": 0, "gate_ok": gate_ok, "item_hits": {}}

    if not gate_ok:
        return {
            "score": 0.0,
            "hits": 0,
            "total": len(targets),
            "gate_ok": False,
            "item_hits": {str(t.get("id", f"PA{i + 1}")): False for i, t in enumerate(targets)},
        }

    # Build (ts_s, host_sentence) index from brief
    sentences = _extract_prose_sentences(brief_text)
    cited_clauses: list[tuple[int, str]] = []
    for sent in sentences:
        for m in SINGLE_TS_RE.finditer(sent):
            cited_clauses.append((parse_timestamp_seconds(m.group(1)), sent))

    item_hits: dict[str, bool] = {}
    hits = 0
    for idx, target in enumerate(targets):
        item_id = str(target.get("id", f"PA{idx + 1}"))
        if "target_ts_s" in target:
            tgt_s = int(target["target_ts_s"])
        else:
            tgt_s = parse_timestamp_seconds(str(target["target_ts"]))
        tol = int(target.get("tolerance_s", default_tolerance_s))
        keywords = [str(k) for k in target.get("keywords", []) if str(k).strip()]

        so = float(
            target.get(
                "host_clause_status_owner",
                status_owner_by_id.get(item_id, 0.0),
            )
        )
        matched = False
        if so >= 0.5:
            for ts_s, host_sent in cited_clauses:
                if abs(ts_s - tgt_s) <= tol:
                    if not keywords or any(kw in host_sent for kw in keywords):
                        matched = True
                        break
        item_hits[item_id] = matched
        if matched:
            hits += 1

    return {
        "score": hits / len(targets),
        "hits": hits,
        "total": len(targets),
        "gate_ok": True,
        "item_hits": item_hits,
    }


def _extract_entities(clause: str) -> set[str]:
    """Extract lightweight content entities (CJK 2-grams excluding stopwords, and ASCII/num tokens)."""
    entities: set[str] = set()
    for seg in re.findall(r"[\u4e00-\u9fff]{2,}", clause):
        for i in range(len(seg) - 1):
            bg = seg[i : i + 2]
            if bg not in _STOP_BIGRAMS:
                entities.add(bg)
    for tok in re.findall(r"[A-Za-z0-9]{2,}", clause):
        entities.add(tok.lower())
    return entities


def _has_connective_coreference(sentences: Sequence[str]) -> tuple[int, int]:
    """Count (coreferent_connectives, total_connectives) across 惟/但/因/遂."""
    total = 0
    coref = 0
    for idx, sent in enumerate(sentences):
        clean = ANY_TS_BRACKET_RE.sub("", sent).strip()
        for m in CONNECTIVES_RE.finditer(clean):
            total += 1
            left = clean[: m.start()].strip()
            right = clean[m.end() :].strip()
            # If connective starts the sentence, look back to previous sentence
            if len(left) < 4 and idx > 0:
                left = ANY_TS_BRACKET_RE.sub("", sentences[idx - 1]).strip()
            e_left = _extract_entities(left)
            e_right = _extract_entities(right)
            if (e_left & e_right) or (e_left and any(a in right for a in ANAPHORA_MARKERS)):
                coref += 1
    return coref, total


def score_r_zh(
    brief_text: str,
    pa_f1: float,
    *,
    compliance: Optional[ComplianceResult] = None,
) -> dict[str, Any]:
    """Score R_zh (weight 0.15).

    Criteria:
      - 29 <= l_sent <= 38 c/sent
      - 1.8 <= N_clauses / N_sents <= 3.5 with <= 3 commas per `。`
      - Shared entity coreference across adversative/causal connectives `惟/但/因/遂`
      - Gated by `min(1.0, PA_F1 / 0.55)`
      - Minus `0.20 * I_pseudo` if pseudo-bullets (`【】`, `- `, `1.`) appear.
    """
    comp = compliance or validate_brief_compliance(brief_text)
    i_pseudo = 1.0 if comp.has_pseudo_bullets else 0.0
    sentences = _extract_prose_sentences(brief_text)
    if not sentences:
        return {
            "score": -0.20 * i_pseudo,
            "r_raw": 0.0,
            "pa_gate": min(1.0, max(0.0, pa_f1) / 0.55),
            "l_sent": 0.0,
            "clauses_per_sent": 0.0,
            "max_commas_per_sent": 0,
            "coref_hits": 0,
            "connective_count": 0,
            "i_pseudo": i_pseudo,
        }

    clean_sents = [re.sub(r"\s+", "", ANY_TS_BRACKET_RE.sub("", s)) for s in sentences]
    clean_sents = [s for s in clean_sents if s]
    n_sents = len(clean_sents)
    if n_sents == 0:
        return {
            "score": -0.20 * i_pseudo,
            "r_raw": 0.0,
            "pa_gate": min(1.0, max(0.0, pa_f1) / 0.55),
            "l_sent": 0.0,
            "clauses_per_sent": 0.0,
            "max_commas_per_sent": 0,
            "coref_hits": 0,
            "connective_count": 0,
            "i_pseudo": i_pseudo,
        }

    # Sentence length score: target 29 <= l_sent <= 38 c/sent
    l_sent = sum(len(s) for s in clean_sents) / n_sents
    if 29.0 <= l_sent <= 38.0:
        s_len = 1.0
    elif l_sent < 29.0:
        s_len = max(0.0, 1.0 - (29.0 - l_sent) / 18.0)
    else:
        s_len = max(0.0, 1.0 - (l_sent - 38.0) / 18.0)

    # Clause density score: 1.8 <= N_clauses / N_sents <= 3.5 AND <= 3 commas per `。`
    n_clauses = 0
    max_commas = 0
    for s in clean_sents:
        parts = [p for p in re.split(r"[，,；;、]", s.rstrip("。！？")) if p]
        n_clauses += max(1, len(parts))
        c_cnt = s.count("，") + s.count(",")
        if c_cnt > max_commas:
            max_commas = c_cnt

    clauses_per_sent = n_clauses / n_sents
    if max_commas > MAX_COMMAS_PER_SENTENCE:
        s_clause = 0.0
    elif 1.8 <= clauses_per_sent <= 3.5:
        s_clause = 1.0
    elif clauses_per_sent < 1.8:
        s_clause = max(0.0, 1.0 - (1.8 - clauses_per_sent) / 1.2)
    else:
        s_clause = max(0.0, 1.0 - (clauses_per_sent - 3.5) / 1.5)

    # Shared entity coreference across 惟/但/因/遂
    coref_hits, conn_cnt = _has_connective_coreference(sentences)
    if conn_cnt == 0:
        s_coref = 0.25
    else:
        s_coref = coref_hits / conn_cnt

    r_raw = 0.40 * s_len + 0.35 * s_clause + 0.25 * s_coref
    pa_gate = min(1.0, max(0.0, pa_f1) / 0.55)
    score = r_raw * pa_gate - 0.20 * i_pseudo

    return {
        "score": score,
        "r_raw": r_raw,
        "pa_gate": pa_gate,
        "l_sent": l_sent,
        "clauses_per_sent": clauses_per_sent,
        "max_commas_per_sent": max_commas,
        "coref_hits": coref_hits,
        "connective_count": conn_cnt,
        "i_pseudo": i_pseudo,
    }


def compute_abs_hydrogen_penalty(e_sev: float) -> float:
    """Exact v1.4 Abs-Hydrogen severe hallucination penalty:
    `-0.25 * E_sev - 0.35 * max(0.0, E_sev - 1.0) ** 2`.
    """
    e = max(0.0, float(e_sev))
    return -0.25 * e - 0.35 * (max(0.0, e - 1.0) ** 2)


def compute_length_floor(k_gold_pa: int) -> int:
    """Exact v1.4 length floor: `C_min = min(330, 68 * K_gold_PA)`."""
    return min(330, 68 * max(0, int(k_gold_pa)))


def compute_length_floor_penalty(stripped_chars: int, k_gold_pa: int) -> tuple[float, int]:
    """Compute shortfall penalty if `stripped_chars < C_min`."""
    c_min = compute_length_floor(k_gold_pa)
    if c_min <= 0 or stripped_chars >= c_min:
        return 0.0, c_min
    shortfall_ratio = (c_min - stripped_chars) / c_min
    return -0.50 * shortfall_ratio, c_min


def _compute_compliance_penalty(comp: ComplianceResult) -> float:
    """Structured penalty for compliance violations to prevent RL reward hacking."""
    pen = 0.0
    vset = set(comp.violations)
    if "over_500c" in vset:
        pen -= 0.25
    if "invalid_heading_count" in vset:
        pen -= 0.15
    if "pre_citation_whitespace" in vset:
        pen -= 0.10
    if "comma_joined_timestamps" in vset:
        pen -= 0.20
    if "trailing_list" in vset:
        pen -= 0.20
    if "pseudo_bullets" in vset:
        pen -= 0.20
    if "too_many_timestamps" in vset:
        pen -= 0.15
    if "timestamp_spacing_lt_60s" in vset:
        pen -= 0.15
    if "too_many_commas_per_sentence" in vset:
        pen -= 0.10
    return pen


def score_brief(
    brief_text: str,
    *,
    tw_d3_items: Sequence[Mapping[str, Any]],
    pa_items: Sequence[Mapping[str, Any]],
    nav_targets: Sequence[Mapping[str, Any]],
    e_sev: float = 0.0,
    k_gold_pa: Optional[int] = None,
    pred_pa_count: Optional[int] = None,
    trap_false_rate: Optional[float] = None,
) -> dict[str, Any]:
    """Compute full v1.4 composite reward and component breakdown for SUMMARY_BRIEF_500."""
    comp = validate_brief_compliance(brief_text)
    tw_res = score_tw_d3(tw_d3_items, brief_text=brief_text, trap_false_rate=trap_false_rate)
    pa_res = score_pa_f1(pa_items, pred_count=pred_pa_count)
    nav_res = score_nav_hr5(
        brief_text,
        nav_targets,
        pa_res["status_owner_by_id"],
        compliance=comp,
    )
    rzh_res = score_r_zh(brief_text, pa_res["score"], compliance=comp)

    abs_pen = compute_abs_hydrogen_penalty(e_sev)
    k_pa = len(pa_items) if k_gold_pa is None else int(k_gold_pa)
    len_pen, c_min = compute_length_floor_penalty(comp.stripped_chars, k_pa)
    comp_pen = _compute_compliance_penalty(comp)

    weighted_sum = (
        0.40 * tw_res["score"]
        + 0.25 * pa_res["score"]
        + 0.20 * nav_res["score"]
        + 0.15 * rzh_res["score"]
    )
    total_reward = weighted_sum + abs_pen + len_pen + comp_pen

    return {
        "reward": total_reward,
        "weighted_components": weighted_sum,
        "components": {
            "TW_d3": tw_res,
            "PA_F1": pa_res,
            "Nav_HR@5": nav_res,
            "R_zh": rzh_res,
        },
        "penalties": {
            "abs_hydrogen": abs_pen,
            "e_sev": float(e_sev),
            "length_floor": len_pen,
            "c_min": c_min,
            "compliance": comp_pen,
        },
        "compliance": comp.to_dict(),
    }
