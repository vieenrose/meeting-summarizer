"""Pure scoring helpers for the Prime8 LiteRT parity gate (no network, no model, no torch).

The v8 scorers (`qa_score_v8`, `title_rag_v8`, `rag_prompt_v8`, `dry_mfa_v3`) are not on `main` yet: they are loaded
lazily by `load_scorers()` from `--ref-root` (a checkout of v8/day1-eval-scrubber) and `--dry-mfa-v3` (AIW stage4).
Unit tests inject stand-ins through the `Scorers` dataclass.
"""
from __future__ import annotations

import importlib.util
import os
import re
import sys
from dataclasses import dataclass
from typing import Callable

DEFAULT_REF_ROOT = "/home/luigi/orca/workspaces/meeting-summarizer/v8-day1-eval-scrubber"
DEFAULT_DRY_MFA_V3 = "/media/big-disk-2/bolt/tmp/v8_brief_g2_stage4/dry_mfa_v3.py"
DEFAULT_REF_JSON = "/media/big-disk-2/bolt/tmp/v8_brief_g2_stage4/eval_v3s40_guardv3.json"
DEFAULT_DATA = "/home/luigi/meeting-summarizer/data/v5/n32k"
OFFICIAL_PIDS = [
    "moneyshow_20260616__p0", "moneyshow_20260624__p0", "moneyshow_20260626__p0", "moneyshow_20260703__p0",
    "moneyshow_20260709__p0", "moneyshow_20260722__p0", "moneyshow_20260806__p0", "moneyshow_20260807__p0",
    "alimeeting_R0008_M0060__p0", "alimeeting_R0014_M0092__p0", "alimeeting_R0014_M0093__p0",
    "alimeeting_R0020_M0183__p0", "ivod_11483__p0", "ivod_11483__p1", "ivod_14888__p0", "ivod_14888__p1",
]
ABSTAIN_ZH, ABSTAIN_EN = "會議記錄中沒有提到", ("do not mention", "does not mention", "not mention")
_CJK = re.compile(r"[一-鿿]")
_TITLE_PREFIX = re.compile(r"^(會議|会议|標題|标题|主題|主题|Title|Meeting)\s*[:：]\s*")


def dom_dir_of(pid: str) -> str:
    return "msdev" if pid.startswith("moneyshow") else "ali20" if pid.startswith("alimeeting") else "q12"


def dom_of(pid: str) -> str:
    return "msdev" if pid.startswith("moneyshow") else "ali20" if pid.startswith("alimeeting") else "ivod"


def transcript_path(data_root: str, pid: str) -> str:
    return os.path.join(data_root, dom_dir_of(pid), "transcripts", f"{pid}.txt")


@dataclass
class Scorers:
    validate_brief: Callable        # text -> obj with .compliant .stripped_chars .violations
    validate_title: Callable        # text -> obj with .valid .checks .length_metric
    statute_audit: Callable         # (summary, transcript) -> {"count", "out_of_transcript_statutes", ...}
    build_title_prompt: Callable    # transcript -> obj with .prompt
    build_brief_prompt: Callable    # transcript -> obj with .prompt
    score_rag: Callable             # (row, response) -> dict(cites_double, cites_single, has_escaped, has_ts, has_bleed, has_loop, fact_overlap)


def _load(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_scorers(ref_root: str = DEFAULT_REF_ROOT, dry_path: str = DEFAULT_DRY_MFA_V3,
                 repo_root: str | None = None) -> Scorers:
    repo_root = repo_root or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    need = [os.path.join(ref_root, "eval", f) for f in ("qa_score_v8.py", "title_rag_v8.py", "rag_prompt_v8.py")]
    need += [dry_path, os.path.join(repo_root, "eval", "v8_day4", "askengine_reward.py")]
    missing = [p for p in need if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError("v8 scorer sources missing (not on main yet; pass --ref-root/--dry-mfa-v3): " + ", ".join(missing))
    if ref_root not in sys.path:
        sys.path.insert(0, ref_root)  # dry_mfa_v3 does `from eval.qa_score_v8 import ...`
    qa = _load(need[0], "qa_score_v8_p")
    tr = _load(need[1], "title_rag_v8_p")
    rp = _load(need[2], "rag_prompt_v8_p")
    dry = _load(dry_path, "dry_mfa_v3_p")
    ar = _load(need[4], "askengine_reward_p")
    return Scorers(qa.validate_brief_compliance, tr.validate_title, dry.audit_statute_grounding,
                   rp.build_title_prompt, rp.build_summary_brief_prompt,
                   lambda row, resp: {**ar.score_response(row, resp, eos=True)})


# ---------------------------------------------------------------- BRIEF
def brief_gate(cands: dict, transcripts: dict, sc: Scorers, ref_chars: dict | None = None,
               tol_mean_abs: float = 80.0) -> dict:
    """Gate 1 on BRIEF_500: compliance N/N, le500 N/N, out_of_transcript_statutes == 0, length delta vs PyTorch."""
    rows, comp, le500, stat_total, stat_ivod, deltas = {}, 0, 0, 0, 0, []
    for pid, text in cands.items():
        bc = sc.validate_brief(text)
        st = sc.statute_audit(text, transcripts[pid])
        comp += bool(bc.compliant)
        le500 += bc.stripped_chars <= 500
        stat_total += st["count"]
        stat_ivod += st["count"] if dom_of(pid) == "ivod" else 0
        d = None
        if ref_chars and pid in ref_chars:
            d = bc.stripped_chars - ref_chars[pid]
            deltas.append(d)
        rows[pid] = {"compliant": bool(bc.compliant), "chars": bc.stripped_chars, "violations": list(bc.violations),
                     "statutes_out": st["count"], "delta_chars": d}
    n = len(cands)
    mean_abs = sum(abs(x) for x in deltas) / len(deltas) if deltas else None
    mean_signed = sum(deltas) / len(deltas) if deltas else None
    gates = {"compliance_all": comp == n and n > 0, "le500_all": le500 == n and n > 0,
             "statutes_zero": stat_total == 0, "length_delta_ok": mean_abs is None or mean_abs <= tol_mean_abs}
    return {"n": n, "compliant": comp, "le500": le500, "out_of_transcript_statutes": stat_total,
            "out_of_transcript_statutes_ivod": stat_ivod, "mean_abs_delta_chars": mean_abs,
            "mean_delta_chars": mean_signed, "tol_mean_abs": tol_mean_abs, "gates": gates,
            "pass": all(gates.values()), "rows": rows}


# ---------------------------------------------------------------- TITLE
def sanitize_title(raw: str) -> str:
    s = raw.strip().splitlines()[0].strip() if raw.strip() else ""
    return _TITLE_PREFIX.sub("", s).strip().strip("「」『』《》\"'[]【】*# ")


def has_title_bleed(raw: str) -> bool:
    if "\n" in raw.strip():
        return True
    if any(t in raw for t in ("##", "- ", "* ", "NOTE", "筆記", "摘要")):
        return True
    return bool(re.search(r"\[\d+:\d+\]", raw))


def title_gate(raws: dict, sc: Scorers, max_cjk: int = 20) -> dict:
    rows, single, bleed, cjk_ok = {}, 0, 0, 0
    for pid, raw in raws.items():
        san = sanitize_title(raw)
        try:
            vt_res = sc.validate_title(raw) if sc is not None else None
        except Exception:
            vt_res = None
        vt_valid = getattr(vt_res, "valid", True) if vt_res is not None else True
        is_single = bool(san) and bool(raw.strip()) and "\n" not in raw.strip() and bool(vt_valid)
        b = has_title_bleed(raw)
        n_cjk = len(_CJK.findall(san))
        single += is_single
        bleed += b
        cjk_ok += n_cjk <= max_cjk
        rows[pid] = {"raw": raw, "sanitized": san, "single_line": is_single, "bleed": b, "cjk_chars": n_cjk}
    n = len(raws)
    gates = {"single_line_all": single == n and n > 0, "zero_bleed": bleed == 0, "cjk_le_max_all": cjk_ok == n and n > 0}
    return {"n": n, "single_line": single, "bleed": bleed, "cjk_le_max": cjk_ok, "max_cjk": max_cjk,
            "gates": gates, "pass": all(gates.values()), "rows": rows}


# ---------------------------------------------------------------- RAG (CheckB_20)
def rag_gate(queries: list, responses: dict, sc: Scorers, require_all_buckets: bool = True) -> dict:
    """Same logic as eval_askengine_tflite.eval_rag_suite, on already-collected responses; excluded items kept in rows."""
    rows, ans_total = {}, 0
    ans_cite_ok = abs_total = abs_ok = en_total = en_ok = loops = ts = bleed = malformed = abs_false_cite = 0
    ans_fact_ok = 0
    excluded_ids = set()
    for q in queries:
        raw = responses[q["id"]]
        gold = q.get("gold_indices", q.get("expected_cites", []))
        row = {"lang": q["lang"], "gold_indices": gold, "gold_facts": q.get("gold_facts", q.get("expected_facts", [])),
               "excerpts": q.get("excerpts", [])}
        s = sc.score_rag(row, raw)
        cd, cs = s["cites_double"], s["cites_single"]
        bad_fmt = bool(cs or s["has_escaped"] or s["has_ts"] or s["has_bleed"])
        loops += bool(s["has_loop"])
        ts += bool(s["has_ts"])
        bleed += bool(s["has_bleed"])
        malformed += bool(cs or s["has_escaped"])
        excluded = bool(q.get("exclude_from_rank"))
        if excluded:
            excluded_ids.add(q["id"])
        if not gold:
            if not excluded: abs_total += 1
            ok_phrase = ABSTAIN_ZH in raw if q["lang"] == "zh-Hant" else any(p in raw.lower() for p in ABSTAIN_EN)
            no_cite = not cd and not cs and not s["has_escaped"]
            if not excluded: abs_false_cite += not no_cite
            passed = ok_phrase and no_cite and not s["has_loop"]
            if not excluded: abs_ok += passed
            cite_ok = None
        else:
            if not excluded: ans_total += 1
            cite_ok = set(gold) == set(cd) and not bad_fmt
            fact_ok_i = s.get("fact_overlap", 0.0) >= 0.5
            if not excluded:
                ans_cite_ok += cite_ok
                ans_fact_ok += fact_ok_i
            passed = cite_ok and not s["has_loop"]  # fact_overlap is ADVISORY only (kappa 0.649), never hard-gates (R2-P1-1)
        if q["lang"] == "en" and not excluded:
            en_total += 1
            en_ok += bool(passed) and not _CJK.search(raw)
        rows[q["id"]] = {"lang": q["lang"], "gold": gold, "cites": cd, "cite_exact": cite_ok, "passed": bool(passed),
                         "fact_ok": bool(s.get("fact_overlap", 0.0) >= 0.5) if gold else None,
                         "loop": bool(s["has_loop"]), "ts_leak": bool(s["has_ts"]), "bleed": bool(s["has_bleed"]),
                         "excluded": bool(q.get("exclude_from_rank")), "response": raw}
    non_empty = len(queries) > 0
    if require_all_buckets:
        gates = {"cites_exact_all": non_empty and ans_total > 0 and ans_cite_ok == ans_total,
                 "abstention_all": abs_ok == abs_total and abs_total > 0,
                 "en_all": en_ok == en_total and en_total > 0, "zero_loops": loops == 0,
                 "zero_ts_bleed_malformed": ts == 0 and bleed == 0 and malformed == 0}
    else:
        gates = {"cites_exact_all": non_empty and (ans_total == 0 or ans_cite_ok == ans_total),
                 "abstention_all": non_empty and (abs_total == 0 or abs_ok == abs_total),
                 "en_all": non_empty and (en_total == 0 or en_ok == en_total), "zero_loops": non_empty and loops == 0,
                 "zero_ts_bleed_malformed": non_empty and ts == 0 and bleed == 0 and malformed == 0}
    return {"n": len(queries), "ans_total": ans_total, "ans_exact_cite_ok": ans_cite_ok, "ans_fact_ok": ans_fact_ok, "abs_total": abs_total,
            "abs_ok": abs_ok, "abs_false_cite": abs_false_cite, "en_total": en_total, "en_ok": en_ok, "loops": loops,
            "ts_leaks": ts, "bleed": bleed, "malformed_cite": malformed, "gates": gates, "pass": all(gates.values()),
            "fact_advisory": ("missing" if ans_total == 0 else "pass" if ans_fact_ok >= min(11, ans_total) else "below-min"),
            "rows": rows}
