#!/usr/bin/env python3
"""Issue #11: paired quality gate for language-matched Prime6 summaries (EN, zh-TW, zh-CN). CPU only, stdlib only
(OpenCC optional). Deterministic checks here; key facts (d3) and contradictions (Hydrogen) are packed for the existing
judges and read back, see `pack-d3`, `pack-hydrogen`, `paired`.

Per summary (`score_unit`) - every check has a boolean `pass`:
  language_fidelity   EN: router says en, <= 12 CJK characters and <= 10 per 100 English words;  zh-TW: router says zh-TW and
                      Simplified-only characters <= 0.5 % of CJK;  zh-CN: router says zh-CN and Traditional-only <= 0.5 %
                      (optionally also checked with OpenCC t2s)
  length (crit2)      characters without [m:ss] anchors <= 2000 per 32k part (zh-TW, zh-CN) / 4500 (en) (scripts/radar2_crit2.py formula)
  topics (crit7)      3..6 "## " sections per part, no list lines (compact format)
  anchors             every [m:ss]/[h:mm:ss] well formed, seconds < 60, inside the meeting; >= 90 % of sentences anchored
  title               single line, 4..36 chars (zh) / 4..80 chars and <= 12 words (en), none of # [ ] " 「」, soft max
                      30 chars (zh), same script/language as the summary
  bleed               no plan line left in the summary, no prompt echo, no meta-guard text, no control tokens

Usage:
  eval_multilingual_gate.py score --manifest M --transcripts DIR --candidate DIR [--out JSON] [--opencc]
  eval_multilingual_gate.py pack-d3 --manifest M --candidate DIR --out-dir DIR [--qa-dir DIR]
  eval_multilingual_gate.py pack-hydrogen --manifest M --candidate DIR --out-dir DIR [--transcripts DIR]
  eval_multilingual_gate.py paired --new SCORES.json --ref SCORES.json [--judge-new R.json --judge-ref R.json]
Candidate dir: {ref_id}.json = {"prose": "...", "title": "...", "plan": "... (optional)", "n_parts": 1 (optional)}.
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lang_router as LR  # noqa: E402

# ---- thresholds (initial values; the zh-TW Prime6 numbers on the same meetings are the calibration baseline) ------------
# crit2 ceiling per language and per 32k part (characters, whitespace counted, anchors excluded). Owner decision (Item 129,
# 2026-12-10): English 4,500 characters (~650-750 words) to match the information density of 2,000 CJK characters.
CAP_CHARS_PER_PART = {LR.ZH_TW: 2000, LR.ZH_CN: 2000, LR.EN: 4500}
DEFAULT_CAP_CHARS = 2000           # lang=None (backwards compatible)
ML07G_FLOOR_CAP = {LR.ZH_TW: 1500, LR.ZH_CN: 1500, LR.EN: 3375}   # 1500 x 4500/2000; 0.07 x transcript chars needs no scaling
TOPICS = (3, 6)                    # crit7, per part
EN_MAX_CJK_PER_WORD = 0.10        # <= 10 CJK characters per 100 English words
EN_MAX_CJK_CHARS = 12              # speaker names such as 王小明 in an English meeting
MAX_OTHER_SCRIPT_SHARE = 0.005     # zh-CN: Traditional-only chars / CJK chars; zh-TW: Simplified-only
MIN_ANCHORED_SENTENCES = 0.90
ANCHOR_SLACK_S = 5
NI_CONTR_PTS = 3.0                 # non-inferiority margin, contradicted share in points (v5 frozen-test rule, +3 pts per set)
NI_D3 = 0.03                       # non-inferiority margin on d3 correct share

ANCHOR = re.compile(r"\[(?:(\d+):)?(\d{1,2}):(\d{2})\]")
ANCHOR_LIKE = re.compile(r"\[[^\[\]\n]*\d+\s*[:：]\s*\d+[^\[\]\n]*\]")        # anything that tries to be an anchor
ANCHOR_STRIP = re.compile(r"\[[\d:]+\]")                                         # crit2 formula
LIST_LINE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+", re.M)
HEADING = re.compile(r"^##\s+\S", re.M)
CONTROL_TOKENS = re.compile(r"<turn\|>|<eos>|<bos>|<\|[a-z_]+\|>|\{tx\}|\{outline\}")
PROMPT_ECHO = re.compile(r"逐字稿：|逐字稿:|Transcript:|請用繁體中文|请用简体中文|Write an easy-to-read|一場會議摘要各段|only the title", re.I)
TITLE_BAD_CHARS = re.compile(r'[#\[\]"「」“”\n\r]')
TITLE_BLEED = re.compile(r"計畫|计划|^\s*Plan\s*[:：]|##|\[\d|標題[:：]|标题[:：]|^\s*title\s*:", re.I)


def _jload(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _jdump(obj, path, **kw):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, **kw)


def clen(prose):
    return len(ANCHOR_STRIP.sub("", prose))


def secs(m):
    return int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + int(m.group(3))


_ABBR = re.compile(r"\b(?:i\.e|e\.g|vs|etc|approx|Mr|Mrs|Ms|Dr|St|No|U\.S|a\.m|p\.m)\.", re.I)
_SENT = re.compile(r"(?:.+?(?:[。！？]|[.!?](?=\s|\[|$)))(?:\s*\[[\d:]+\])*|.+")


def sentences(prose, min_chars=8):
    """Line-bounded sentence units (heading lines skipped, list marker removed). A sentence ends at 。！？ or at . ! ? followed
    by space/anchor/end; the anchor(s) after the terminator stay with their sentence."""
    units = []
    for line in prose.split("\n"):
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line.strip())
        if not line or line.startswith("#"):
            continue
        line = _ABBR.sub(lambda m: m.group(0).replace(".", "\u0001"), line)      # i.e. e.g. vs. etc. Dr. ... are not sentence ends
        units += [m.group(0).strip().replace("\u0001", ".") for m in _SENT.finditer(line)]
    return [u for u in units if len(ANCHOR_STRIP.sub("", u).strip()) >= min_chars]


def _opencc_leaks(text):
    try:
        from opencc import OpenCC
    except ImportError:
        return None
    conv = OpenCC("t2s").convert(text)
    if len(conv) == len(text):
        return sum(a != b for a, b in zip(text, conv))
    return abs(len(set(text) - set(conv)))               # phrase-level conversion changed the length: count changed chars


def check_language(lang, text, use_opencc=False):
    cjk, words, simp, trad = LR.count_units(text)
    det = LR.detect(text, default=None) if cjk + words >= LR.MIN_EVIDENCE else None
    got = det.lang if det else None
    v = {"expected": lang, "detected": got, "cjk": cjk, "en_words": words, "simp_only": simp, "trad_only": trad}
    if lang == LR.EN:
        rate = cjk / max(1, words)
        v.update(cjk_per_en_word=round(rate, 4), pass_=got == LR.EN and cjk <= EN_MAX_CJK_CHARS and rate <= EN_MAX_CJK_PER_WORD)
    elif lang == LR.ZH_CN:
        leak = trad / max(1, cjk)
        v["trad_leak_share"] = round(leak, 5)
        ok = got == LR.ZH_CN and leak <= MAX_OTHER_SCRIPT_SHARE
        if use_opencc:
            o = _opencc_leaks(text)
            v["opencc_leaked_chars"] = o
            ok = ok and (o is None or o / max(1, cjk) <= MAX_OTHER_SCRIPT_SHARE)
        v["pass_"] = ok
    else:
        leak = simp / max(1, cjk)
        v["simp_leak_share"] = round(leak, 5)
        v["pass_"] = got == LR.ZH_TW and leak <= MAX_OTHER_SCRIPT_SHARE
    v["pass"] = v.pop("pass_")
    return v


def cap_for(lang=None):
    return CAP_CHARS_PER_PART.get(lang, DEFAULT_CAP_CHARS)


def check_length(prose, n_parts=1, tx_chars=None, lang=None):
    """crit2: chars (anchors excluded) <= cap(lang) x n_parts. `lang=None` keeps the legacy 2000-char cap.
    ML07G floor (informational, a decode-time rule): min(1500, 0.07 x transcript chars) for zh; English transcripts carry ~2.5x
    more characters per fact, so 0.07 x transcript chars already scales and only the 1500 ceiling is scaled to 3375 (x 4500/2000)."""
    n = clen(prose)
    cap = cap_for(lang) * n_parts
    floor = min(ML07G_FLOOR_CAP.get(lang, 1500), 0.07 * tx_chars) if tx_chars else None
    return {"chars": n, "cap": cap, "pass": 0 < n <= cap, "min_floor_chars": floor, "below_floor": bool(floor and n < floor)}


def check_topics(prose, n_parts=1):
    k = len(HEADING.findall(prose))
    lists = len(LIST_LINE.findall(prose))
    lo, hi = TOPICS[0], TOPICS[1] * n_parts
    return {"topics": k, "range": [lo, hi], "list_lines": lists, "pass": lo <= k <= hi and lists == 0}


def check_anchors(prose, duration_s=None):
    text = prose
    like = ANCHOR_LIKE.findall(text)
    good = [m for m in ANCHOR.finditer(text)]
    bad = [a for a in like if not ANCHOR.fullmatch(a)]
    bad += [m.group(0) for m in good if int(m.group(3)) >= 60 or (m.group(1) is not None and int(m.group(2)) >= 60)]
    out_of_range = []
    if duration_s:
        out_of_range = [m.group(0) for m in good if secs(m) > duration_s + ANCHOR_SLACK_S]
    sents = sentences(prose)
    anchored = sum(bool(ANCHOR.search(s)) for s in sents)
    share = anchored / max(1, len(sents))
    return {"anchors": len(good), "malformed": len(bad), "out_of_range": len(out_of_range), "sentences": len(sents),
            "anchored_share": round(share, 4),
            "pass": bool(good) and not bad and not out_of_range and share >= MIN_ANCHORED_SENTENCES}


def check_title(title, lang, summary_lang_ok=True):
    t = title or ""
    lo, hi = LR.TITLE_LIMITS[lang]
    stripped = t.strip()
    single = "\n" not in stripped and "\r" not in stripped and bool(stripped)
    n = len(stripped)
    words = len(stripped.split()) if lang == LR.EN else None
    cjk, ew, simp, trad = LR.count_units(stripped)
    if lang == LR.EN:
        lang_ok = cjk == 0
        soft = n <= LR.TITLE_SOFT_MAX[lang] and words <= 12
    elif lang == LR.ZH_CN:
        lang_ok = trad == 0 and cjk >= 2
        soft = n <= LR.TITLE_SOFT_MAX[lang]
    else:
        lang_ok = simp == 0 and cjk >= 2
        soft = n <= LR.TITLE_SOFT_MAX[lang]
    bad = bool(TITLE_BAD_CHARS.search(stripped)) if single else True
    bleed = bool(TITLE_BLEED.search(stripped)) or bool(CONTROL_TOKENS.search(t)) or bool(PROMPT_ECHO.search(t))
    return {"title": stripped, "chars": n, "words": words, "single_line": single, "forbidden_chars": bad, "within_grammar": lo <= n <= hi,
            "within_soft_max": soft, "language_ok": lang_ok, "bleed": bleed,
            "pass": single and not bad and lo <= n <= hi and soft and lang_ok and not bleed}


def check_bleed(prose, lang):
    plan, rest = LR.split_plan(prose)
    guard = re.compile(LR.META_GUARD[lang], re.M)
    hits = {"plan_line_left": plan is not None, "prompt_echo": bool(PROMPT_ECHO.search(rest)),
            "control_tokens": bool(CONTROL_TOKENS.search(rest)), "meta_guard": bool(guard.search(rest))}
    return {**hits, "pass": not any(hits.values())}


def score_unit(lang, prose, title=None, plan=None, n_parts=1, duration_s=None, tx_chars=None, use_opencc=False):
    """Score one summary (`prose` as stored by the pipeline, plan line already removed or not) and its title."""
    p_plan, body = LR.split_plan(prose)
    checks = {
        "language_fidelity": check_language(lang, body, use_opencc),
        "length": check_length(body, n_parts, tx_chars, lang),
        "topics": check_topics(body, n_parts),
        "anchors": check_anchors(body, duration_s),
        "title": check_title(title, lang),
        "bleed": check_bleed(prose, lang),
    }
    return {"lang": lang, "checks": checks, "pass": all(c["pass"] for c in checks.values()),
            "failed": [k for k, c in checks.items() if not c["pass"]]}


# ---- manifest-driven run -----------------------------------------------------------------------------------------------
def load_manifest(path):
    return _jload(path)


def read_tx(dir_, ref_id):
    p = os.path.join(dir_, ref_id + ".txt")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return f.read()


def run_scores(manifest, cand_dir, tx_dir=None, use_opencc=False):
    rows = []
    for m in manifest["meetings"]:
        p = os.path.join(cand_dir, m["ref_id"] + ".json")
        if not os.path.exists(p):
            rows.append({"id": m["ref_id"], "lang": m["lang"], "missing": True, "pass": False, "failed": ["missing"]})
            continue
        d = _jload(p)
        tx = read_tx(tx_dir, m["ref_id"]) if tx_dir else None
        routed = LR.classify(tx) if tx else None
        dur = m.get("duration_s") or None
        if tx:
            ts = [secs(x) for x in ANCHOR.finditer("\n".join(l.split("]", 1)[0] + "]" for l in tx.splitlines() if l.startswith("[")))]
            dur = max(ts) if ts else dur
        r = score_unit(m["lang"], d.get("prose", ""), d.get("title"), d.get("plan"), d.get("n_parts", 1), dur, len(tx) if tx else m.get("chars"), use_opencc)
        r.update(id=m["ref_id"], router_lang=routed, routing_ok=(routed == m["lang"]) if routed else None)
        if routed and routed != m["lang"]:
            r["pass"] = False; r["failed"].append("routing")
        rows.append(r)
    return rows


def aggregate(rows):
    out = {}
    for lang in LR.LANGS:
        rs = [r for r in rows if r["lang"] == lang]
        if not rs:
            continue
        out[lang] = {"n": len(rs), "pass": sum(r["pass"] for r in rs), "pass_rate": round(sum(r["pass"] for r in rs) / len(rs), 4),
                     "by_check": {k: sum(r.get("checks", {}).get(k, {}).get("pass", False) for r in rs)
                                  for k in ("language_fidelity", "length", "topics", "anchors", "title", "bleed")}}
    return out


# ---- judge hooks -------------------------------------------------------------------------------------------------------
def pack_d3(manifest, cand_dir, out_dir, qa_dir=None):
    """qa_score_d3.py compatible layout: OUT/cand_{lang}/{ref_id}.json (prose, title), qa dir per language, job file.
    qa_score_d3.py arguments come in triples QA_DIR CAND_DIR OUT_JSON; QA dirs hold {id}.json = {"id","questions":[{"q","options"[5],
    "key","slice","trap"}],"slices"} (eval/qa_build*.py). References without a QA file are listed in qa_todo.json."""
    os.makedirs(out_dir, exist_ok=True)
    jobs, todo = [], []
    for lang in LR.LANGS:
        ms = [m for m in manifest["meetings"] if m["lang"] == lang]
        if not ms:
            continue
        cd = os.path.join(out_dir, f"cand_{lang}"); os.makedirs(cd, exist_ok=True)
        qd = os.path.join(qa_dir or os.path.join(out_dir, "qa_mcq"), lang)
        have = 0
        for m in ms:
            src = os.path.join(cand_dir, m["ref_id"] + ".json")
            if not os.path.exists(src):
                continue
            d = _jload(src)
            _jdump({"id": m["ref_id"], "prose": LR.split_plan(d.get("prose", ""))[1], "title": d.get("title")},
                   os.path.join(cd, m["ref_id"] + ".json"), ensure_ascii=False)
            if os.path.exists(os.path.join(qd, m["ref_id"] + ".json")):
                have += 1
            else:
                todo.append({"ref_id": m["ref_id"], "lang": lang, "expected_qa": os.path.join(qd, m["ref_id"] + ".json")})
        jobs.append({"lang": lang, "qa_dir": qd, "cand_dir": cd, "out_json": os.path.join(out_dir, f"d3_{lang}.json"), "qa_ready": have, "n": len(ms)})
    cmd = "~/.venvs/d3/bin/python eval/qa_score_d3.py " + " ".join(f"{j['qa_dir']} {j['cand_dir']} {j['out_json']}" for j in jobs if j["qa_ready"])
    man = {"judge": "d3-turbo (eval/qa_score_d3.py), pe 0.3", "jobs": jobs, "command": cmd, "note": "needs a GPU: run outside this CPU-only harness"}
    _jdump(man, os.path.join(out_dir, "d3_manifest.json"), ensure_ascii=False, indent=1)
    _jdump(todo, os.path.join(out_dir, "qa_todo.json"), ensure_ascii=False, indent=1)
    return man, todo


def pack_hydrogen(manifest, cand_dir, out_dir, tx_dir=None):
    """judge_hydrogen.py inputs: OUT/report_{lang}.json = {"candidate","rows":[{"id","sentence"}]} (units = `sentences`),
    OUT/split_{lang}.json = {"heldout":[ids]}, and the command (judge_hydrogen.TR has no entry for these sets:
    use `python3 eval_multilingual_gate.py hydrogen ...` which registers --transcripts for the set name)."""
    os.makedirs(out_dir, exist_ok=True)
    rep = {}
    for lang in LR.LANGS:
        rows, ids = [], []
        for m in manifest["meetings"]:
            p = os.path.join(cand_dir, m["ref_id"] + ".json")
            if m["lang"] != lang or not os.path.exists(p):
                continue
            body = LR.split_plan(_jload(p).get("prose", ""))[1]
            ids.append(m["ref_id"]); rows += [{"id": m["ref_id"], "sentence": s} for s in sentences(body)]
        if not ids:
            continue
        rp, sp = os.path.join(out_dir, f"report_{lang}.json"), os.path.join(out_dir, f"split_{lang}.json")
        _jdump({"candidate": cand_dir, "rows": rows}, rp, ensure_ascii=False, indent=1)
        _jdump({"heldout": ids}, sp)
        rep[lang] = {"report": rp, "split": sp, "units": len(rows), "meetings": len(ids),
                     "command": f"python3 eval/v6_multilingual/eval_multilingual_gate.py hydrogen --set v6multi_{lang} --transcripts {tx_dir or '<TX_DIR>'} --report {rp} --out-dir {os.path.join(out_dir, 'hydro_' + lang)}"}
    _jdump(rep, os.path.join(out_dir, "hydrogen_manifest.json"), ensure_ascii=False, indent=1)
    return rep


def run_hydrogen(a):
    """Registers the set -> transcripts dir in eval/judge_hydrogen.py (TR is a module dict) and runs its main()."""
    sys.path.insert(0, os.path.join(HERE, ".."))
    import judge_hydrogen as J
    J.TR[a.set] = os.path.abspath(a.transcripts)
    sys.argv = ["judge_hydrogen.py", a.set, a.report, "--out-dir", a.out_dir, "--workers", str(a.workers)]
    J.main()


def judge_stats(path):
    """contradicted share and per-1000-char rate from a judge_hydrogen / judge_prose_tx report."""
    rows = _jload(path)["rows"]
    ok = [r for r in rows if r.get("verdict") in ("supported", "contradicted", "unsupported")]
    n = max(1, len(ok))
    chars = sum(len(ANCHOR_STRIP.sub("", r["sentence"])) for r in ok) or 1
    c = sum(r["verdict"] == "contradicted" for r in ok)
    return {"units": len(ok), "contradicted": c, "contr_share_pts": 100 * c / n, "contr_per_1000_chars": 1000 * c / chars,
            "unsupported_share_pts": 100 * sum(r["verdict"] == "unsupported" for r in ok) / n, "unparsed": len(rows) - len(ok)}


def paired(new_rows, ref_rows, judge_new=None, judge_ref=None, d3_new=None, d3_ref=None):
    """Non-inferiority of the new candidate against the reference run on the SAME meetings (rows of run_scores).
    Deterministic checks: every ref_id that passes in the reference must pass in the new run (no regression), and the
    new pass rate per language must be >= the reference's. Judges (optional): contradiction share <= ref + NI_CONTR_PTS,
    d3 correct share >= ref - NI_D3."""
    ref = {r["id"]: r for r in ref_rows}
    regress = [r["id"] for r in new_rows if ref.get(r["id"], {}).get("pass") and not r["pass"]]
    res = {"regressions": regress, "new": aggregate(new_rows), "ref": aggregate(ref_rows)}
    res["pass_rate_ok"] = all(res["new"][l]["pass_rate"] >= res["ref"].get(l, {"pass_rate": 0})["pass_rate"] for l in res["new"])
    if judge_new and judge_ref:
        res["contradiction"] = {"new_pts": judge_new["contr_share_pts"], "ref_pts": judge_ref["contr_share_pts"],
                                "ok": judge_new["contr_share_pts"] <= judge_ref["contr_share_pts"] + NI_CONTR_PTS}
    if d3_new is not None and d3_ref is not None:
        res["key_facts_d3"] = {"new": d3_new, "ref": d3_ref, "ok": d3_new >= d3_ref - NI_D3}
    gates = [res["pass_rate_ok"], not regress] + [v["ok"] for k, v in res.items() if k in ("contradiction", "key_facts_d3")]
    res["gate_pass"] = all(gates)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score"); s.add_argument("--manifest", default=os.path.join(HERE, "manifest_multilingual_ref.json"))
    s.add_argument("--transcripts"); s.add_argument("--candidate", required=True); s.add_argument("--out"); s.add_argument("--opencc", action="store_true")
    d = sub.add_parser("pack-d3"); d.add_argument("--manifest", default=os.path.join(HERE, "manifest_multilingual_ref.json"))
    d.add_argument("--candidate", required=True); d.add_argument("--out-dir", required=True); d.add_argument("--qa-dir")
    h = sub.add_parser("pack-hydrogen"); h.add_argument("--manifest", default=os.path.join(HERE, "manifest_multilingual_ref.json"))
    h.add_argument("--candidate", required=True); h.add_argument("--out-dir", required=True); h.add_argument("--transcripts")
    r = sub.add_parser("hydrogen"); r.add_argument("--set", required=True); r.add_argument("--transcripts", required=True)
    r.add_argument("--report", required=True); r.add_argument("--out-dir", required=True); r.add_argument("--workers", type=int, default=3)
    p = sub.add_parser("paired"); p.add_argument("--new", required=True); p.add_argument("--ref", required=True)
    p.add_argument("--judge-new"); p.add_argument("--judge-ref")
    a = ap.parse_args()
    if a.cmd == "score":
        rows = run_scores(load_manifest(a.manifest), a.candidate, a.transcripts, a.opencc)
        res = {"rows": rows, "aggregate": aggregate(rows), "all_pass": all(x["pass"] for x in rows)}
        if a.out:
            _jdump(res, a.out, ensure_ascii=False, indent=1)
        print(json.dumps(res["aggregate"], ensure_ascii=False, indent=1))
        sys.exit(0 if res["all_pass"] else 1)
    if a.cmd == "pack-d3":
        man, todo = pack_d3(load_manifest(a.manifest), a.candidate, a.out_dir, a.qa_dir)
        print(json.dumps(man, ensure_ascii=False, indent=1)); print(f"{len(todo)} references without QA (qa_todo.json)")
    elif a.cmd == "pack-hydrogen":
        print(json.dumps(pack_hydrogen(load_manifest(a.manifest), a.candidate, a.out_dir, a.transcripts), ensure_ascii=False, indent=1))
    elif a.cmd == "hydrogen":
        run_hydrogen(a)
    elif a.cmd == "paired":
        n, rf = _jload(a.new)["rows"], _jload(a.ref)["rows"]
        jn = judge_stats(a.judge_new) if a.judge_new else None
        jr = judge_stats(a.judge_ref) if a.judge_ref else None
        res = paired(n, rf, jn, jr)
        print(json.dumps(res, ensure_ascii=False, indent=1)); sys.exit(0 if res["gate_pass"] else 1)


if __name__ == "__main__":
    main()
