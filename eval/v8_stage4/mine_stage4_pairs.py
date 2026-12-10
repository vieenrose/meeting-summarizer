#!/usr/bin/env python3
"""Prime8 g2_stage4 step 4.4: mine the 288 Span-LN-DPO pairs (g2_span_lndpo_288_v4.jsonl).

Composition (stratum -> count): brief_repair 120 (Carbon surgical repair of flagged greedy outputs),
brief_spark 96 (Spark-gated on-policy clean vs flagged rollouts), rag_abs 32, rag_ans_cite 24
(12 cite-error rollouts + 12 synthetic anti-bare-cite), title 16.

Sub-commands (a pipeline; only ``rollout`` and ``audit`` need a GPU / the Spark server, the rest is CPU):
  rollout      GPU. r5_sft greedy (temp 0.0) + temp 0.55 x N=4 rollouts -> rollouts.jsonl (resumable)
  audit        Spark NO_THINK_COT audit of BRIEF rollouts -> audit.jsonl (resumable)
  pack-carbon  Pack Carbon surgical-repair prompts for flagged ivod/msdev/ali greedy outputs
               (batches <= 160 KB + manifest.json)
  parse-carbon Parse Carbon JSON answers, keep only valid minimal repairs -> repairs.jsonl
  synth-bare   12 anti-bare-cite counterfactual pairs (RAG_ANS_CITE) -> bare_pairs.jsonl
  assemble     Build g2_span_lndpo_288_v4.jsonl with strict assertions (counts, unique ids, zero overlap)
  selftest     CPU-only check of the pure functions on synthetic data

Pair schema (superset of v3): id, src_id, sids, task_type, bucket, nll_weight, messages, chosen,
rejected, stratum, weight_mode, lambda_nll, domain, spark_n_bad, l_bad_spans ([[char_start, char_end]]
into ``rejected``).
"""
import argparse
import difflib
import hashlib
import json
import os
import pathlib
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

STAGE4_DIR = "/media/big-disk-2/bolt/tmp/v8_brief_g2_stage4"
STEP_DIR = os.path.join(STAGE4_DIR, "step44_45")
DEFAULT_POOL = os.path.join(STAGE4_DIR, "step43_prep", "r5_sft_1600_mix.jsonl")
R4B_MIX = "/media/big-disk-2/bolt/tmp/v8_brief_g2_sft_v5_22k_r4b/sft_v5_22k_r4b_mix.jsonl"
R5_CKPT = os.path.join(STAGE4_DIR, "r5_sft_ckpt", "step_100")
ROLLOUTS = os.path.join(STEP_DIR, "rollouts.jsonl")
AUDIT = os.path.join(STEP_DIR, "audit.jsonl")
CARBON_DIR = os.path.join(STEP_DIR, "carbon_repair_prompts")
REPAIRS = os.path.join(STEP_DIR, "repairs.jsonl")
BARE = os.path.join(STEP_DIR, "bare_pairs.jsonl")
FINAL = os.path.join(STEP_DIR, "g2_span_lndpo_288_v4.jsonl")

MAX_BYTES = 163840
TARGET_MAX_BYTES = 158000
STRIPPED_CAP = 450          # spans beyond this many stripped chars are "tail" errors
ROLLOUT_TEMP = 0.55
ROLLOUT_N = 4

COUNTS = {"brief_repair": 120, "brief_spark": 96, "rag_abs": 32, "rag_ans_cite": 24, "title": 16}
N_CITE_ERROR, N_BARE = 12, 12
DOMAIN_QUOTAS = {
    "brief_repair": {"ivod": 50, "msdev": 50, "ali": 20},
    "brief_spark": {"ivod": 44, "msdev": 40, "ali": 12},
}
LENGTH_RATIO = (0.75, 1.33)  # len(y_l)/len(y_w) window for Spark-gated pairs (labels are length-noisy)
STRATUM_META = {
    "brief_repair": ("BRIEF_500", "span_repair", 0.35),
    "brief_spark": ("BRIEF_500", "span_spark", 0.25),
    "rag_abs": ("RAG_ABS", "prefix", 0.50),
    "rag_ans_cite": ("RAG_ANS_CITE", "uniform", 0.50),
    "title": ("TITLE", "uniform", 0.50),
}
CITE_RE = re.compile(r"\[M\d+\s*\|\s*\d{4}-\d{2}-\d{2}\s*\|\s*\d+:\d{2}(?::\d{2})?\]")
ANY_TS_BRACKET_RE = re.compile(r"[\[［]\d{1,2}:\d{2}(?::\d{2})?(?:\s*[,，、]\s*\d{1,2}:\d{2}(?::\d{2})?)*[\]］]")
H2_PREFIX_RE = re.compile(r"^##[ \t]+(?=\S)")
BARE_CITE_RE = re.compile(r"(?m)^\s*\[?M\d+\s*\|\s*\d{4}-\d{2}-\d{2}\s*\|\s*\d+:\d{2}(?::\d{2})?\]?\s*$")
ABS_MARKERS = ("未提及", "資訊不足", "無法確認", "沒有提到", "無法回答", "矛盾")


# =============================================================================================
# Pure helpers (unit-tested)
# =============================================================================================
def _scratch_paths():
    """Shared scratch import paths (defined in eval_stage4_7gates; imported lazily to avoid cycles)."""
    from eval_stage4_7gates import _scratch_paths as _sp
    return _sp()


def _assert_single_bos(ids, tok):
    bos = getattr(tok, "bos_token_id", None)
    if bos is not None and hasattr(ids, "shape") and ids.shape[1] >= 1:
        assert int(ids[0, 0]) == int(bos), "expected leading <bos>"
        assert ids.shape[1] < 2 or int(ids[0, 1]) != int(bos), "double <bos> tokenization skew"


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def append_jsonl(path, obj):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def extract_transcript(content):
    tx = content.split("[逐字稿]\n", 1)[1] if "[逐字稿]\n" in content else content
    if "\n[任務:" in tx:
        tx = tx.rsplit("\n[任務:", 1)[0]
    return tx.strip()


def domain_of(row):
    """ivod / msdev (moneyshow + earnings) / ali (alimeeting + roundtables) from the first source id."""
    sid = (row.get("sids") or [row.get("id", "")])[0]
    if sid.startswith("ivod_"):
        return "ivod"
    if sid.startswith(("moneyshow_", "earnings_")):
        return "msdev"
    if sid.startswith(("alimeeting_", "tw_roundtables_")):
        return "ali"
    return {"legislative": "ivod", "financial": "msdev", "workplace": "ali"}.get(row.get("domain"), "ali")


def summary_sentences(text):
    """Non-empty lines that are not ``##`` headers (the unit the Spark audit indexes, 1-based)."""
    return [ln for ln in text.split("\n") if ln.strip() and not ln.lstrip().startswith("##")]


def sentence_char_spans(text, idxs):
    """[start, end) char spans of the 1-based flagged sentence indices (``summary_sentences`` order)."""
    wanted = set(idxs)
    spans, k, pos = [], 0, 0
    for ln in text.split("\n"):
        start, end = pos, pos + len(ln)
        pos = end + 1
        if not ln.strip() or ln.lstrip().startswith("##"):
            continue
        k += 1
        if k in wanted:
            spans.append([start, end])
    return spans


def _strip_line_for_count(ln):
    """Match eval/qa_score_v8.strip_citations_and_format: strip citations/timestamps; on ``## `` headings
    strip only the marker, COUNTING the heading title characters."""
    ln = CITE_RE.sub("", ln)
    ln = ANY_TS_BRACKET_RE.sub("", ln)
    m = H2_PREFIX_RE.match(ln)
    if m:
        ln = ln[m.end():]
    return ln


def stripped_chars(text):
    """Stripped-char count matching qa_score_v8: heading titles counted, ``##`` marker/citations/timestamps/whitespace removed."""
    return sum(len(re.sub(r"\s+", "", _strip_line_for_count(ln))) for ln in text.split("\n"))


def tail_span_after(text, limit=STRIPPED_CAP):
    """Char span [start, len) of the text beyond the first ``limit`` stripped body characters, or None."""
    count, pos = 0, 0
    for ln in text.split("\n"):
        line_start = pos
        pos += len(ln) + 1
        m = H2_PREFIX_RE.match(ln)
        start_off = m.end() if m else 0
        # spans in ln to skip (citations / timestamp brackets)
        skip = [(mm.start(), mm.end()) for mm in CITE_RE.finditer(ln)] + [(mm.start(), mm.end()) for mm in ANY_TS_BRACKET_RE.finditer(ln)]
        def _skipped(o):
            return any(a <= o < b for a, b in skip)
        for off in range(start_off, len(ln)):
            if _skipped(off):
                continue
            if ln[off].isspace():
                continue
            count += 1
            if count > limit:
                return [line_start + off, len(text)]
    return None


def merge_spans(spans):
    out = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def count_h2(text):
    return len(re.findall(r"(?m)^## ", text))


def struct_fail(text):
    """BRIEF_500 structural failure: header count outside 2..3 or stripped body above 500."""
    return count_h2(text) not in (2, 3) or stripped_chars(text) > 500


def prose_chars(text):
    """Characters of prose outside citations (bracketed or bare) and bullet markers."""
    t = CITE_RE.sub("", text)
    t = BARE_CITE_RE.sub("", t)
    t = re.sub(r"\bM\d+\s*\|\s*\d{4}-\d{2}-\d{2}\s*\|\s*\d+:\d{2}(?::\d{2})?", "", t)
    return len(re.sub(r"[\s*\-•\[\]|]", "", t))


def is_bare_cite(text, min_prose=20):
    return bool(text.strip()) and prose_chars(text) < min_prose


def check_rag_abs_fail(yl):
    """v4 (tightened): fail iff a citation marker is present OR no abstention marker is present."""
    if "[M" in yl or "[[" in yl:
        return True
    return not any(m in yl for m in ABS_MARKERS)


def check_rag_ans_fail(yl, chosen):
    if yl.strip() == chosen.strip() or not yl.strip() or "##" in yl:
        return True
    if not re.search(r"\[M\d+", yl) or is_bare_cite(yl):
        return True
    return any(m in yl for m in ("未提及", "無法確認", "沒有提到")) and not CITE_RE.search(yl)


def check_title_fail(yl, chosen):
    s = yl.strip()
    return (not s) or s == chosen.strip() or "\n" in s or "#" in s or "[" in s or len(s) > 20


def make_bare_rejected(chosen, variant):
    """Strip all prose from ``chosen`` and keep only its citation lines (the observed v3 failure)."""
    cites = CITE_RE.findall(chosen)
    if not (cites):
        raise ValueError('chosen answer has no citation')
    seen, uniq = set(), []
    for c in cites:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    lines = [c if variant == "bracket" else c[1:-1].strip() for c in uniq]
    return "\n".join(lines)


def synth_bare_cite_pairs(rows, n=N_BARE, seed=7):
    """n counterfactual pairs from RAG answers with citations: y_w grounded prose + cite, y_l bare cite lines."""
    cands = [r for r in rows
             if r.get("mode") == "RAG_QA" and r.get("rag_cell") == "m_cite_zh_ans"
             and len(CITE_RE.findall(r["completion"])) >= 1 and prose_chars(r["completion"]) >= 20
             and "##" not in r["completion"]]
    cands.sort(key=lambda r: r["id"])
    if not (len(cands) >= n):
        raise ValueError(f'only {len(cands)} cited-answer rows for {n} anti-bare pairs')
    random.Random(seed).shuffle(cands)
    pairs = []
    for i, r in enumerate(cands[:n]):
        chosen = r["completion"].strip()
        rejected = make_bare_rejected(chosen, "plain" if i % 2 == 0 else "bracket")
        if not (prose_chars(chosen) >= 20 and is_bare_cite(rejected) and (chosen != rejected)):
            raise ValueError("validation failed: prose_chars(chosen) >= 20 and is_bare_cite(rejected) and (chosen != rejected)")
        pairs.append(make_pair("rag_ans_cite", f"bare_{r['id']}", r, chosen, rejected, bucket="anti_bare_cite"))
    return pairs


def _src_question(src):
    q = src.get("question") or src.get("query") or ""
    if q:
        return q
    for m in reversed(src.get("messages", []) or []):
        if m.get("role") == "user":
            c = m.get("content", "")
            if isinstance(c, str) and c.strip():
                return c.strip()
    return ""


def make_pair(stratum, pid, src, chosen, rejected, bucket=None, spark_n_bad=None, bad_spans=None):
    from overlap_scrubber import extract_row_sids
    task, mode, lam = STRATUM_META[stratum]
    sids = sorted(set(src.get("sids", []) or []) | extract_row_sids(src))
    pair = {
        "id": pid, "src_id": src["id"], "sids": sids, "task_type": task,
        "bucket": bucket or stratum, "nll_weight": lam, "messages": src["messages"],
        "chosen": chosen, "rejected": rejected, "stratum": stratum, "weight_mode": mode,
        "lambda_nll": lam, "domain": domain_of(src),
        "question": _src_question(src), "query": src.get("query") or src.get("question") or "",
        "excerpts": src.get("excerpts", []) or [],
    }
    if spark_n_bad is not None:
        pair["spark_n_bad"] = spark_n_bad
    if bad_spans:
        pair["l_bad_spans"] = bad_spans
    return pair


def validate_repair(orig, repaired, min_ratio=0.55, max_changed_frac=0.5):
    """A Carbon repair is accepted only if it is a *surgical* edit that keeps the BRIEF_500 shape."""
    if not isinstance(repaired, str) or repaired.strip() == orig.strip():
        return False, "unchanged"
    if "```" in repaired or "[M" in repaired or re.search(r"\[\d+:\d{2}\]", repaired):
        return False, "forbidden marker"
    if struct_fail(repaired):
        return False, "structure"
    if not (270 <= stripped_chars(repaired) <= 500):
        return False, "stripped length"
    a, b = orig.strip().split("\n"), repaired.strip().split("\n")
    if difflib.SequenceMatcher(a=orig, b=repaired, autojunk=False).ratio() < min_ratio:
        return False, "rewrite too large"
    changed = sum(1 for t, *_ in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes() if t != "equal")
    n_lines = max(len(a), len(b))
    if changed == 0 or changed / n_lines > max_changed_frac:
        return False, "changed lines"
    return True, "ok"


def length_ratio_ok(chosen, rejected, window=LENGTH_RATIO):
    return window[0] <= len(rejected) / max(1, len(chosen)) <= window[1]


def bad_spans_for(text, bad_idxs):
    spans = sentence_char_spans(text, bad_idxs)
    tail = tail_span_after(text)
    if tail:
        spans.append(tail)
    return merge_spans(spans)


def pick_with_quotas(cands, quotas, seed):
    """Deterministically pick ``quotas[domain]`` candidates per domain (one per src_id), best first.

    cands: list of dicts with 'domain', 'src_id', 'score' (higher = better). Raises if a quota is unmet.
    """
    rng = random.Random(seed)
    out = []
    for dom, q in sorted(quotas.items()):
        pool = [c for c in cands if c["domain"] == dom]
        rng.shuffle(pool)
        pool.sort(key=lambda c: -c["score"])
        seen, taken = set(), []
        for c in pool:
            if c["src_id"] in seen:
                continue
            seen.add(c["src_id"])
            taken.append(c)
            if len(taken) == q:
                break
        if not (len(taken) == q):
            raise ValueError(f'domain {dom}: only {len(taken)} candidates for quota {q}')
        out.extend(taken)
    return out


def assemble_pairs(cands_by_stratum, counts=None, domain_quotas=None, seed=13, overlap_check=None):
    # overlap_check=None -> mandatory strict_overlap_check (vendored overlap_scrubber).
    # Tests pass an explicit mock; production callers get no way to skip the leakage gate.
    """Select + validate the final pair list. ``cands_by_stratum[s]`` is a list of pair dicts (with 'score')."""
    counts = counts or COUNTS
    domain_quotas = domain_quotas or DOMAIN_QUOTAS
    final = []
    for s, n in counts.items():
        cands = cands_by_stratum.get(s, [])
        if s in domain_quotas:
            if not (sum(domain_quotas[s].values()) == n):
                raise ValueError(f'{s}: domain quotas != {n}')
            picked = pick_with_quotas([dict(c, src_id=c["src_id"]) for c in cands], domain_quotas[s], seed)
        else:
            picked = sorted(cands, key=lambda c: (-c.get("score", 0), c["id"]))
            seen, uniq = set(), []
            for c in picked:
                key = c["id"]
                if key in seen:
                    continue
                seen.add(key)
                uniq.append(c)
            picked = uniq[:n]
        if not (len(picked) == n):
            raise ValueError(f'{s}: {len(picked)} pairs, need {n}')
        final.extend(picked)
    for p in final:
        p.pop("score", None)
    ids = [p["id"] for p in final]
    if not (len(set(ids)) == len(ids)):
        raise ValueError('duplicate pair ids')
    if not (len(final) == sum(counts.values())):
        raise ValueError(f'{len(final)} != {sum(counts.values())}')
    for p in final:
        if not (p['chosen'].strip() and p['rejected'].strip() and (p['chosen'] != p['rejected'])):
            raise ValueError(p['id'])
        if not (p['stratum'] in COUNTS):
            raise ValueError("validation failed: p['stratum'] in COUNTS")
        if p["stratum"] == "brief_spark":
            if not (p.get('l_bad_spans')):
                raise ValueError(f"{p['id']}: no bad spans")
    (overlap_check or strict_overlap_check)(final)
    return final


def strict_overlap_check(rows):
    """Zero overlap vs dev / v8test / v6test / eval sets via the vendored overlap_scrubber (same dir)."""
    from overlap_scrubber import assert_strict_zero_overlap, load_all_exclusions
    # Pass FULL pair dicts (id+src_id+sids+question/query+excerpts) — stripping fields neutralized qid/question/snippet checks.
    return assert_strict_zero_overlap([dict(r) for r in rows], load_all_exclusions())


# =============================================================================================
# Carbon surgical-repair prompts
# =============================================================================================
PROMPT_HEADER_REPAIR = """你是 Prime8 會議紀要的 Conservative Teacher（外科式修復版）。下方每個項目含：完整逐字稿、一份既有摘要，以及被事實審核標記為「有問題」的句子編號。請只做**最小必要編輯**，修復被標記的句子（以及因此必須連動修改的相鄰詞），其餘句子必須逐字保留。

## 硬性規則
1. 維持 2..3 個 `## ` 標題、6..9 句單一論點短句；去標記字數 270..360 字（絕不超過 450 字）；零 `[MM:SS]` 時間戳記；不可使用條列符號。
2. 被標記句只能依逐字稿改成有依據的陳述，或在無依據時刪去該句；不可新增逐字稿沒有的事實，不可將「A的B」改寫為「A與B」，不可把合併理由當尾巴，不可改變主詞角色（委員會／主管／全體員工）。
3. 不要修改未被標記的句子，不要改動標題，除非標題本身被標記。
4. 修復後若超過 450 字，優先刪除被標記的句子而非縮寫其他句子。

## 輸出格式（必須 100% 嚴格遵守）
只輸出一個 JSON 陣列（不可加 markdown 圍欄，不可加開場白或結語），順序與 `id` 必須與下方一致：
[{"id": "<項目ID>", "summary": "## 標題一\\n句子一。\\n..."}]

---
"""


def format_repair_item(item):
    sents = summary_sentences(item["text"])
    flagged = "；".join(f"第{i}句「{sents[i - 1]}」" for i in item["bad_idxs"] if 0 < i <= len(sents)) or "（結構問題）"
    return (f"### 項目 id={item['id']}\n[逐字稿]\n{item['transcript']}\n[既有摘要]\n{item['text']}\n"
            f"[被標記的句子]\n{flagged}\n\n")


def pack_repair_batches(items, header=PROMPT_HEADER_REPAIR, max_bytes=TARGET_MAX_BYTES):
    """Greedy packing; each batch <= ``max_bytes`` UTF-8 bytes. Oversize single items are returned as skipped."""
    hb = len(header.encode("utf-8"))
    batches, cur, cur_b, skipped = [], [], hb, []
    for it in items:
        blk = format_repair_item(it)
        b = len(blk.encode("utf-8"))
        if hb + b > max_bytes:
            skipped.append(it["id"])
            continue
        if cur and cur_b + b > max_bytes:
            batches.append(cur)
            cur, cur_b = [], hb
        cur.append((it, blk))
        cur_b += b
    if cur:
        batches.append(cur)
    return batches, skipped


def parse_carbon_answer(raw):
    s = raw.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    obj = json.loads(s)
    if not (isinstance(obj, list)):
        raise ValueError("validation failed: isinstance(obj, list)")
    return {str(o["id"]): o["summary"] for o in obj if isinstance(o, dict) and "id" in o and "summary" in o}


# =============================================================================================
# Sub-commands
# =============================================================================================
def cmd_rollout(args):
    import torch
    from transformers import LogitsProcessorList
    if not (torch.cuda.device_count() == 1):
        raise ValueError('expected exactly 1 visible GPU (set CUDA_VISIBLE_DEVICES)')
    for _p in _scratch_paths():
        sys.path.insert(0, _p)
    from load_day4e_32k import load_day4e_32k
    from dry_mfa_v3 import BriefStructGuardV3, DryMfaLogitsProcessorV3
    from peft import PeftModel

    base, tok = load_day4e_32k(weight=1.0, device="cuda:0")
    model = PeftModel.from_pretrained(base, args.ckpt, is_trainable=False).eval()
    done = set()
    if os.path.exists(args.out):
        done = {(r["id"], r["k"]) for r in load_jsonl(args.out)}
    pool = load_jsonl(args.pool)
    for r in pool:
        mode = r.get("mode")
        if mode not in ("BRIEF_500", "RAG_QA", "TITLE"):
            continue
        if mode == "RAG_QA" and r.get("rag_cell") not in ("m_cite_zh_abs", "m_cite_zh_ans"):
            continue
        ks = ([("greedy", 0.0)] if mode == "BRIEF_500" else []) + [(f"t{ROLLOUT_TEMP}_{j}", ROLLOUT_TEMP) for j in range(ROLLOUT_N)]
        for k, temp in ks:
            if (r["id"], k) in done:
                continue
            p_str = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = tok.encode(p_str, return_tensors="pt", add_special_tokens=False).to("cuda:0")
            _assert_single_bos(ids, tok)
            procs = [DryMfaLogitsProcessorV3(tok, prompt_len=ids.shape[1], multiplier=0.8, base=1.75, allowed_length=2)]
            if mode == "BRIEF_500":
                procs.append(BriefStructGuardV3(tok, prompt_len=ids.shape[1]))
            kw = {"max_new_tokens": 512 if mode == "BRIEF_500" else 384,
                  "logits_processor": LogitsProcessorList(procs), "pad_token_id": tok.eos_token_id}
            kw.update({"do_sample": True, "temperature": temp, "top_p": 0.92} if temp > 0 else {"do_sample": False})
            with torch.no_grad():
                out = model.generate(ids, **kw)
            text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
            append_jsonl(args.out, {"id": r["id"], "k": k, "temp": temp, "mode": mode, "text": text})


def cmd_audit(args):
    for _p in _scratch_paths():
        sys.path.insert(0, _p)
    from spark_adversarial_audit_v3 import audit_document
    pool = {r["id"]: r for r in load_jsonl(args.pool)}
    done = set()
    if os.path.exists(args.out):
        done = {(r["id"], r["k"]) for r in load_jsonl(args.out)}
    for ro in load_jsonl(args.rollouts):
        if ro["mode"] != "BRIEF_500" or (ro["id"], ro["k"]) in done:
            continue
        sf = struct_fail(ro["text"])
        rec = {"id": ro["id"], "k": ro["k"], "struct_fail": sf, "n_bad": 0, "bad_idxs": []}
        if not sf:
            tx = extract_transcript(pool[ro["id"]]["messages"][-1]["content"])
            res = audit_document(f"{ro['id']}_{ro['k']}", tx, ro["text"], enable_thinking=False,
                                 max_tokens=3072, timeout=180, retries=2)
            rec.update({"n_bad": int(res["n_bad"]), "bad_idxs": list(res["bad_idxs"])})
        append_jsonl(args.out, rec)


def _load_rollout_tables(args):
    pool = {r["id"]: r for r in load_jsonl(args.pool)}
    ro = {}
    for r in load_jsonl(args.rollouts):
        ro.setdefault(r["id"], {})[r["k"]] = r
    au = {}
    if os.path.exists(args.audit):
        for r in load_jsonl(args.audit):
            au.setdefault(r["id"], {})[r["k"]] = r
    return pool, ro, au


def cmd_pack_carbon(args):
    pool, ro, au = _load_rollout_tables(args)
    items = []
    for pid, ks in sorted(ro.items()):
        g = ks.get("greedy")
        if g is None or pool[pid].get("mode") != "BRIEF_500":
            continue
        a = au.get(pid, {}).get("greedy", {"struct_fail": struct_fail(g["text"]), "n_bad": 0, "bad_idxs": []})
        if a["n_bad"] <= 0 and not a["struct_fail"]:
            continue
        dom = domain_of(pool[pid])
        items.append({"id": pid, "domain": dom, "text": g["text"], "bad_idxs": a["bad_idxs"],
                      "transcript": extract_transcript(pool[pid]["messages"][-1]["content"])})
    items.sort(key=lambda it: (it["domain"], it["id"]))
    batches, skipped = pack_repair_batches(items)
    os.makedirs(args.carbon_dir, exist_ok=True)
    for fn in os.listdir(args.carbon_dir):
        if fn.startswith("repair_batch_") or fn == "manifest.json":
            os.remove(os.path.join(args.carbon_dir, fn))
    manifest = {"max_bytes": MAX_BYTES, "n_items": len(items), "skipped_oversize": skipped, "batches": []}
    for i, batch in enumerate(batches):
        body = PROMPT_HEADER_REPAIR + "".join(blk for _, blk in batch)
        data = body.encode("utf-8")
        if not (len(data) <= MAX_BYTES):
            raise ValueError(f'batch {i} is {len(data)} bytes')
        name = f"repair_batch_{i:03d}.txt"
        with open(os.path.join(args.carbon_dir, name), "wb") as f:
            f.write(data)
        manifest["batches"].append({"file": name, "bytes": len(data), "ids": [it["id"] for it, _ in batch]})
    with open(os.path.join(args.carbon_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print(f"PACK_CARBON_OK: items={len(items)} batches={len(batches)} skipped={len(skipped)} "
          f"max_bytes={max([b['bytes'] for b in manifest['batches']] or [0])}")


def cmd_parse_carbon(args):
    pool, ro, au = _load_rollout_tables(args)
    kept = rej = 0
    open(args.repairs, "w").close()
    for fn in sorted(os.listdir(args.answers_dir)):
        if not fn.endswith(".json"):
            continue
        for pid, summ in parse_carbon_answer(open(os.path.join(args.answers_dir, fn), encoding="utf-8").read()).items():
            g = ro.get(pid, {}).get("greedy")
            if g is None:
                rej += 1
                continue
            ok, why = validate_repair(g["text"], summ)
            if ok:
                kept += 1
                append_jsonl(args.repairs, {"id": pid, "repaired": summ.strip(), "orig": g["text"],
                                            "bad_idxs": au.get(pid, {}).get("greedy", {}).get("bad_idxs", [])})
            else:
                rej += 1
                print(f"reject {pid}: {why}")
    print(f"PARSE_CARBON_OK: kept={kept} rejected={rej}")


def cmd_synth_bare(args):
    pairs = synth_bare_cite_pairs(load_jsonl(args.mix), n=N_BARE)
    with open(args.out, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"SYNTH_BARE_OK: {len(pairs)} pairs -> {args.out}")


def cmd_assemble(args):
    pool, ro, au = _load_rollout_tables(args)
    mix_rows = load_jsonl(args.mix)
    cands = {s: [] for s in COUNTS}
    # surgical repair
    for rep in load_jsonl(args.repairs):
        src = pool[rep["id"]]
        spans = bad_spans_for(rep["orig"], rep["bad_idxs"])
        c = make_pair("brief_repair", f"repair_{rep['id']}", src, rep["repaired"], rep["orig"],
                      spark_n_bad=len(rep["bad_idxs"]), bad_spans=spans)
        c["score"] = len(rep["bad_idxs"])
        cands["brief_repair"].append(c)
    # Spark-gated on-policy pairs
    for pid, ks in ro.items():
        src = pool[pid]
        if src.get("mode") != "BRIEF_500":
            continue
        scored = [(k, au.get(pid, {}).get(k)) for k in ks]
        clean = [(k, a) for k, a in scored if a and not a["struct_fail"] and a["n_bad"] == 0]
        bad = [(k, a) for k, a in scored if a and not a["struct_fail"] and a["n_bad"] > 0]
        for kw_, aw in clean[:1]:
            for kl_, al in sorted(bad, key=lambda x: -x[1]["n_bad"])[:1]:
                yw, yl = ks[kw_]["text"], ks[kl_]["text"]
                if not length_ratio_ok(yw, yl):
                    continue
                spans = bad_spans_for(yl, al["bad_idxs"])
                c = make_pair("brief_spark", f"spark_{pid}", src, yw, yl, spark_n_bad=al["n_bad"], bad_spans=spans)
                c["score"] = al["n_bad"]
                cands["brief_spark"].append(c)
    # RAG / TITLE from rollouts failing the (tightened) checks against the gold completion
    by_id = {r["id"]: r for r in mix_rows}
    for pid, ks in ro.items():
        src = by_id.get(pid) or pool.get(pid)
        if src is None or src.get("mode") == "BRIEF_500":
            continue
        gold = src["completion"].strip()
        for k, r in sorted(ks.items()):
            yl = r["text"]
            stratum = None
            if src.get("mode") == "TITLE" and check_title_fail(yl, gold):
                stratum = "title"
            elif src.get("rag_cell") == "m_cite_zh_abs" and check_rag_abs_fail(yl):
                stratum = "rag_abs"
            elif src.get("rag_cell") == "m_cite_zh_ans" and check_rag_ans_fail(yl, gold):
                stratum = "rag_ans_cite"
            if stratum:
                c = make_pair(stratum, f"{stratum}_{pid}", src, gold, yl, bucket="cite_error" if stratum == "rag_ans_cite" else None)
                c["score"] = 0
                cands[stratum].append(c)
                break
    cite_err = sorted(cands["rag_ans_cite"], key=lambda c: c["id"])[:N_CITE_ERROR]
    if not (len(cite_err) == N_CITE_ERROR):
        raise ValueError(f'only {len(cite_err)} cite-error pairs')
    cands["rag_ans_cite"] = cite_err + load_jsonl(args.bare)
    final = assemble_pairs(cands, seed=args.seed, overlap_check=strict_overlap_check)
    with open(args.out, "w", encoding="utf-8") as f:
        for p in final:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    sha = hashlib.sha256(open(args.out, "rb").read()).hexdigest()[:16]
    print(f"ASSEMBLE_OK: {len(final)} pairs sha={sha} -> {args.out}")


def cmd_selftest(_):
    rows = [{"id": f"ans{i}", "sids": [f"ivod_{i}"], "mode": "RAG_QA", "rag_cell": "m_cite_zh_ans",
             "messages": [{"role": "user", "content": "q"}],
             "completion": f"財政部表示稅收成長{i}成，主因是出口回升且內部需求同步改善 [M1 | 2026-08-15 | 0:{i:02d}]"} for i in range(20)]  # prose>=20 for all i (selftest fix)
    pairs = synth_bare_cite_pairs(rows, n=12)
    if not (len(pairs) == 12 and all((is_bare_cite(p['rejected']) and (not is_bare_cite(p['chosen'])) for p in pairs))):
        raise ValueError("validation failed: len(pairs) == 12 and all((is_bare_cite(p['rejected']) and (not is_bare_cite(p['chosen'])) for p in pairs))")
    print("MINE_SELFTEST_OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn, **flags):
        p = sub.add_parser(name)
        p.set_defaults(func=fn)
        for flag, default in flags.items():
            p.add_argument("--" + flag.replace("_", "-"), default=default)
        return p

    p = add("rollout", cmd_rollout, pool=DEFAULT_POOL, out=ROLLOUTS, ckpt=R5_CKPT)
    p = add("audit", cmd_audit, pool=DEFAULT_POOL, rollouts=ROLLOUTS, out=AUDIT)
    p = add("pack-carbon", cmd_pack_carbon, pool=DEFAULT_POOL, rollouts=ROLLOUTS, audit=AUDIT, carbon_dir=CARBON_DIR)
    p = add("parse-carbon", cmd_parse_carbon, pool=DEFAULT_POOL, rollouts=ROLLOUTS, audit=AUDIT,
            answers_dir=os.path.join(CARBON_DIR, "answers"), repairs=REPAIRS)
    p = add("synth-bare", cmd_synth_bare, mix=R4B_MIX, out=BARE)
    p = add("assemble", cmd_assemble, pool=DEFAULT_POOL, rollouts=ROLLOUTS, audit=AUDIT, mix=R4B_MIX,
            repairs=REPAIRS, bare=BARE, out=FINAL)
    p.add_argument("--seed", type=int, default=13)
    sub.add_parser("selftest").set_defaults(func=cmd_selftest)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
