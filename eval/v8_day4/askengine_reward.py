#!/usr/bin/env python3
"""Deterministic verifiable reward for Prime Minutes AskEngine RAG RLVR."""
import argparse
import collections
import json
import re

DOUBLE_CITE_RE = re.compile(r"\[\[(\d+)\]\]")
SINGLE_CITE_RE = re.compile(r"(?<!\[)\[(\d+)\](?!\])")
ESCAPED_CITE_RE = re.compile(r"\\\[\[|\\\|\]")
TS_LEAK_RE = re.compile(r"(?<!\d)\d{1,2}:\d{2}(?::\d{2})?(?!\d)")
HEADING_BLEED_RE = re.compile(r"(?:^|\n)\s*#{1,3}\s|-\s*\[\d+:\d+")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")

CURRENCY_PATTERNS = {
    "USD": re.compile(r"\bUSD\b|\bUS\$|\$", re.I),
    "TWD": re.compile(r"\b(?:TWD|NTD)\b|NT\$", re.I),
    "RMB": re.compile(r"\b(?:RMB|CNY)\b|¥", re.I),
    "EUR": re.compile(r"\bEUR\b|€", re.I),
}
CURRENCY_ZH_HINTS = {
    "USD": ("美元", "美金"),
    "TWD": ("台幣", "臺幣", "新台幣", "新臺幣"),
    "RMB": ("人民幣",),
    "EUR": ("歐元",),
}


def has_repetition_loop(text: str) -> bool:
    s = re.sub(r"\s+", " ", text.strip())
    if len(s) < 30:
        return False
    # Check 12-char substring repetition >= 3 times
    counts = collections.Counter(s[i : i + 12] for i in range(0, len(s) - 11, 3))
    if counts and counts.most_common(1)[0][1] >= 3:
        return True
    # Check word 4-gram repetition >= 3 times (for EN)
    words = s.lower().split()
    if len(words) >= 12:
        wgrams = collections.Counter(tuple(words[i : i + 4]) for i in range(len(words) - 3))
        if wgrams and wgrams.most_common(1)[0][1] >= 3:
            return True
    return False


def unmentioned_currency_penalty(resp: str, excerpts: list[str]) -> float:
    ex_text = "\n".join(excerpts)
    pen = 0.0
    for code, pat in CURRENCY_PATTERNS.items():
        if pat.search(resp):
            # Allowed if pattern or zh hint appears in excerpts
            allowed = bool(pat.search(ex_text)) or any(h in ex_text for h in CURRENCY_ZH_HINTS.get(code, ()))
            if not allowed:
                pen += 0.35
    return min(0.7, pen)


def fact_overlap(resp: str, gold_facts: list[str]) -> float:
    if not gold_facts:
        return 1.0
    resp_low = resp.lower()
    hits = 0
    for f in gold_facts:
        # Support "A / B" alternatives
        alts = [a.strip() for a in f.split("/") if a.strip()]
        if any(a.lower() in resp_low for a in alts):
            hits += 1
    return hits / len(gold_facts)


def score_response(row: dict, response: str, eos: bool = True) -> dict:
    resp = response.strip()
    lang = row.get("lang", "zh-Hant")
    gold_indices = list(row.get("gold_indices", []))
    gold_set = set(gold_indices)
    excerpts = row.get("excerpts", [])
    n_ex = len(excerpts) if excerpts else 6
    is_abs = (len(gold_indices) == 0)

    cites_double = [int(x) for x in DOUBLE_CITE_RE.findall(resp)]
    cites_single = [int(x) for x in SINGLE_CITE_RE.findall(resp)]
    has_escaped = bool(ESCAPED_CITE_RE.search(resp))
    has_ts = bool(TS_LEAK_RE.search(resp))
    has_bleed = bool(HEADING_BLEED_RE.search(resp))
    has_loop = has_repetition_loop(resp)

    reward = 0.0
    details = {
        "cites_double": cites_double,
        "cites_single": cites_single,
        "has_escaped": has_escaped,
        "has_ts": has_ts,
        "has_bleed": has_bleed,
        "has_loop": has_loop,
        "eos": eos,
    }

    if not resp:
        return {"reward": -1.5, **details}

    if is_abs:
        # Abstention trap
        if lang == "zh-Hant":
            clean_phrase = ("會議記錄中沒有提到" in resp)
        else:
            low = resp.lower()
            clean_phrase = ("do not mention" in low or "does not mention" in low or "not mention" in low)

        if clean_phrase:
            reward += 0.65
        else:
            reward -= 0.60

        if len(cites_double) == 0 and len(cites_single) == 0 and not has_escaped:
            reward += 0.35
        else:
            reward -= 0.75 * min(2, len(cites_double) + len(cites_single) + int(has_escaped))

        max_c = 120 if lang == "zh-Hant" else 140
        if len(resp) <= max_c:
            reward += 0.15
        else:
            reward -= min(0.40, (len(resp) - max_c) / 200.0)
    else:
        # Answerable query
        found_set = set(cites_double)
        valid_found = {c for c in found_set if 1 <= c <= n_ex}
        bad_range = {c for c in found_set if c < 1 or c > n_ex}
        distractor_cites = valid_found - gold_set

        tp = len(valid_found & gold_set)
        prec = tp / len(valid_found) if valid_found else 0.0
        rec = tp / len(gold_set) if gold_set else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        # Citation adherence (+0.65 max)
        if valid_found:
            reward += 0.65 * f1
        else:
            reward -= 0.50

        if distractor_cites:
            reward -= 0.25 * min(2, len(distractor_cites))
        if bad_range:
            reward -= 0.35

        # Fact grounding (+0.40 max)
        f_ov = fact_overlap(resp, row.get("gold_facts", []))
        reward += 0.40 * f_ov
        details["fact_overlap"] = round(f_ov, 3)

        # Penalize false abstention on answerable query
        if "沒有提到" in resp or "do not mention" in resp.lower() or "does not mention" in resp.lower():
            reward -= 0.70

    # Format & bracket hygiene penalties (apply to all)
    if cites_single:
        reward -= 0.45 * min(2, len(cites_single))
    if has_escaped:
        reward -= 0.50
    if has_ts:
        reward -= 0.45
    if has_bleed:
        reward -= 0.45
    if has_loop:
        reward -= 0.65
    if not eos:
        reward -= 0.40

    # Language consistency & currency guard
    n_cjk = len(CJK_RE.findall(resp))
    if lang == "en":
        if n_cjk > 0:
            reward -= min(0.60, 0.12 * n_cjk)
        else:
            reward += 0.10
        reward -= unmentioned_currency_penalty(resp, excerpts)
    else:
        if n_cjk >= 4:
            reward += 0.05
        else:
            reward -= 0.40

    # Conciseness budget (AskEngine 320 tokens ~ <= 450 chars)
    if len(resp) > 450:
        reward -= min(0.40, (len(resp) - 450) / 400.0)

    details["reward"] = round(reward, 4)
    return details


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-wover", default="")
    ap.add_argument("--out-dir", default="/media/big-disk-2/bolt/tmp/s12_rag_rl")
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()

    if args.test:
        r1 = {"lang": "zh-Hant", "gold_indices": [2], "gold_facts": ["30天"], "excerpts": ["[[1]] a", "[[2]] b"]}
        print("good zh:", score_response(r1, "公司提供三十天（30天）長假 [[2]]。", True))
        print("single bracket:", score_response(r1, "公司提供 30天 長假 [2]。", True))
        print("ts leak:", score_response(r1, "公司提供 30天 長假 0:38 [[2]]。", True))
        r2 = {"lang": "zh-Hant", "gold_indices": [], "gold_facts": ["會議記錄中沒有提到"], "excerpts": ["[[1]] a"]}
        print("good abs:", score_response(r2, "會議記錄中沒有提到。", True))
        print("bad abs:", score_response(r2, "會議記錄中沒有提到 [[1]]。", True))
        r3 = {"lang": "en", "gold_indices": [1], "gold_facts": ["250"], "excerpts": ["[[1]] MoneyShow · 1:40\nS1: 輝達籌資兩百五十億"]}
        print("good en:", score_response(r3, "NVIDIA raised 250 billion [[1]].", True))
        print("bad currency en:", score_response(r3, "NVIDIA raised $250 billion [[1]].", True))


if __name__ == "__main__":
    main()
