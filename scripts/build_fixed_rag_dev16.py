#!/usr/bin/env python3
"""Build fixed, model-independent, entity/number-grounded N=16 held-out RAG_QA dev set.

Uses ONLY the base /media/big-disk-2/bolt/bf16 model (never a candidate LoRA adapter)
to generate 8 concrete comparison questions over pairs of held-out dev chunks,
yielding 8 answerable items + 8 genuine unanswerable chunk-drop traps (N=16).
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import sys
from typing import Any

REPO_ROOT = pathlib.Path("/home/luigi/orca/workspaces/meeting-summarizer/v8-day1-eval-scrubber")
sys.path.insert(0, str(REPO_ROOT))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "/media/big-disk-2/bolt/bf16"
DAY2_DIR = pathlib.Path("/media/big-disk-2/bolt/tmp/v8_day2")
DAY1_DIR = DAY2_DIR / "day1_teacher"
DATASET_PATH = DAY2_DIR / "v8_day2_sft_dataset.jsonl"
V5_N32K_DIR = pathlib.Path("/home/luigi/meeting-summarizer/data/v5/n32k")
OUT_PATH = pathlib.Path.home() / ".cache" / "v8_day4" / "fixed_rag_dev16.json"

TS_LINE_RE = re.compile(r"^\[(\d{1,2}:\d{2}(?::\d{2})?)\]\s*(.+)$")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")

BANNED_GENERIC_PHRASES = (
    "討論了什麼主題",
    "兩項議題分別是",
    "討論的重點為何",
    "兩會議分別討論了什麼",
    "兩段會議分別討論了什麼",
    "分別討論了什麼",
    "主要內容為何",
    "核心議題為何",
    "有什麼共同點",
    "各自的主題",
    "片段A",
    "片段B",
    "片段一",
    "片段二",
)

# Concrete entity/number patterns: numbers with units, percentages, English tickers/acronyms,
# Taiwanese/Chinese laws, agencies, companies, people, meeting topics
ENTITY_NUM_RE = re.compile(
    r"(?:"
    r"第\d+條(?:之\d+)?"
    r"|\d+(?:\.\d+)?[%％億元萬千百點條款項年週天日倍口元碼個名件次]"
    r"|[A-Z]{2,}[A-Za-z0-9-]*"
    r"|台積電|臺積電|聯發科|輝達|美光|國巨|台達電|臺達電|光寶科|聯電|南亞科|華邦電|群創|紅海|智源|新唐|諾華|臺光電|台光電|聯準會|央行|外資|散戶"
    r"|公司法第?\d*條?|藥事法|再生醫療|蘇僑華|陳嘉華|林維洲|邱大元|邱奕穎|張敏|朱家紅|王建文|李兆華|川普|伊朗|高之鵬|蔣委員|邱太炎"
    r"|行政院|立法院|時代力量|國民黨|民進黨|民眾黨"
    r"|文藝晚會|員工就餐|集體工作餐|食堂|伙食|年會|節目|山東蓬萊|浙江溫州|劉哥|五日均線|月線|季線|記憶體|矽光子|AI伺服器"
    r")"
)


def strip_ts_and_spk(text: str) -> str:
    s = re.sub(r"\[\d{1,2}:\d{2}(?::\d{2})?\]", " ", text)
    s = re.sub(r"\bS\d+\s*:", " ", s)
    return s


def extract_clean_chunks(part_id: str, text: str) -> list[dict[str, Any]]:
    """Extract clean, CJK-rich chunks skipping intro [0:00] boilerplate and ASR noise."""
    chunks: list[dict[str, Any]] = []
    cur_lines: list[str] = []
    cur_ts: str | None = None
    cur_len = 0
    for raw_ln in text.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        m = TS_LINE_RE.match(ln)
        if not m:
            continue
        ts_str, body = m.group(1), m.group(2)
        # Skip intro [0:00] greeting or non-CJK ASR garbage lines
        if ts_str in ("0:00", "00:00") and ("理財" in body or "歡迎收看" in body):
            continue
        if len(CJK_RE.findall(body)) < 8:
            continue
        if cur_ts is None:
            cur_ts = ts_str
        cur_lines.append(ln)
        cur_len += len(ln) + 1
        if cur_len >= 300:
            chunk_text = "\n".join(cur_lines)[:480]
            chunks.append(
                {
                    "part_id": part_id,
                    "sid": part_id.split("__p")[0],
                    "date": "2026-08-15",
                    "timestamp": cur_ts,
                    "text": chunk_text,
                }
            )
            cur_lines = []
            cur_ts = None
            cur_len = 0
    return chunks


def extract_salient_terms(text: str) -> list[str]:
    """Extract concrete named entities / numbers / domain terms from a chunk (excluding timestamps/speakers)."""
    clean = strip_ts_and_spk(text)
    terms: list[str] = []
    for m in ENTITY_NUM_RE.finditer(clean):
        tok = m.group(0).strip()
        if len(tok) >= 2 and tok not in terms:
            terms.append(tok)
    return terms


def question_terms_in_chunk(query: str, chunk_text: str) -> list[str]:
    """Return concrete entity/number terms present in BOTH query and chunk_text."""
    clean_chunk = strip_ts_and_spk(chunk_text)
    q_terms = extract_salient_terms(query)
    matched = [t for t in q_terms if t in clean_chunk]
    return matched


def is_valid_concrete_question(
    query: str,
    c1_text: str,
    c2_text: str,
    dist_chunks: list[dict[str, Any]],
) -> tuple[bool, list[str], str]:
    """Verify:
    1. No generic phrasing
    2. Contains concrete entity/number appearing verbatim in c1 or c2 (ideally both)
    3. All target entities/terms from the question have 0 occurrences in all 3 distractor chunks
    """
    q = query.strip()
    if len(q) < 10 or len(q) > 70:
        return False, [], f"bad_length:{len(q)}"
    if re.search(r"\[\d{1,2}:\d{2}", q):
        return False, [], "contains_timestamp"
    for bad in BANNED_GENERIC_PHRASES:
        if bad in q:
            return False, [], f"generic_phrase:{bad}"
    if "?" not in q and "？" not in q and "為何" not in q and "多少" not in q and "哪些" not in q and "如何" not in q and "什麼" not in q:
        return False, [], "not_a_question"

    m1 = question_terms_in_chunk(q, c1_text)
    m2 = question_terms_in_chunk(q, c2_text)
    if not m1 or not m2:
        return False, [], f"missing_entity_coverage:m1={m1},m2={m2}"

    target_terms = sorted(set(m1 + m2), key=len, reverse=True)
    target_terms = [t for t in target_terms if len(t) >= 2]
    if not target_terms:
        return False, [], "no_target_terms_ge_2"

    for dc in dist_chunks:
        dc_clean = strip_ts_and_spk(dc["text"])
        for t in target_terms:
            if t in dc_clean:
                return False, target_terms, f"distractor_leak:{t}_in_{dc['part_id']}"

    return True, target_terms, "ok"


def main() -> None:
    torch.set_num_threads(4)
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"Expected 1 visible GPU (GPU 1), got {torch.cuda.device_count()}")

    manifest = json.loads((DAY1_DIR / "manifest_track_b_v2_scrubbed_sha256.json").read_text())
    v8_sids = set(manifest["split"]["v8test_sids"])
    train_sids: set[str] = set()
    for ln in DATASET_PATH.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            train_sids.update(json.loads(ln).get("sids", []))

    dev_files = (
        sorted((V5_N32K_DIR / "msdev/transcripts").glob("*.txt"))[:8]
        + sorted((V5_N32K_DIR / "ali20/transcripts").glob("*.txt"))[:4]
        + sorted((V5_N32K_DIR / "q12/transcripts").glob("*.txt"))[:4]
    )
    assert len(dev_files) == 16
    for p in dev_files:
        sid = p.stem.split("__p")[0]
        assert sid not in v8_sids and sid not in train_sids, f"Overlap on {sid}"

    # Extract clean chunks per part_id (using middle chunks where content is dense)
    chunks_by_part: dict[str, list[dict[str, Any]]] = {}
    for p in dev_files:
        pid = p.stem
        chs = extract_clean_chunks(pid, p.read_text(encoding="utf-8"))
        assert chs, f"No clean chunks for {pid}"
        chunks_by_part[pid] = chs

    # Pick one entity-rich chunk per part_id
    rep_chunk: dict[str, dict[str, Any]] = {}
    for pid, chs in chunks_by_part.items():
        # Score by number of salient entity/number matches
        scored = sorted(chs, key=lambda c: len(extract_salient_terms(c["text"])), reverse=True)
        rep_chunk[pid] = scored[0]

    part_ids = list(rep_chunk.keys())
    print("Selected 16 representative chunks:")
    for pid in part_ids:
        terms = extract_salient_terms(rep_chunk[pid]["text"])[:8]
        print(f"  {pid} [{rep_chunk[pid]['timestamp']}]: terms={terms}")

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.bfloat16,
        attn_implementation={"text_config": "sdpa", "audio_config": "eager", "vision_config": "sdpa"},
    )
    for tower_name in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
        tower = getattr(getattr(model, "model", model), tower_name, None)
        if tower is not None:
            tower.to("cpu")
            setattr(getattr(model, "model", model), tower_name, None)
    model = model.to("cuda")
    model.eval()

    def gen_q(prompt: str) -> str:
        formatted = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = tok(formatted, return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda")
        with torch.inference_mode():
            out = model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=72,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip().splitlines()[0].strip()

    # Pair the 16 parts into 8 disjoint pairs: (0,1), (2,3), ..., (14,15)
    # Wait: ivod_11483__p0 and __p1 share sid, ivod_14888__p0 and __p1 share sid.
    # Let's pair across different sids for variety, using all 16 parts!
    pairs = [
        (part_ids[0], part_ids[1]),   # msdev 0,1
        (part_ids[2], part_ids[3]),   # msdev 2,3
        (part_ids[4], part_ids[5]),   # msdev 4,5
        (part_ids[6], part_ids[7]),   # msdev 6,7
        (part_ids[8], part_ids[9]),   # ali20 0,1
        (part_ids[10], part_ids[11]), # ali20 2,3
        (part_ids[12], part_ids[14]), # q12 ivod_11483__p0 + ivod_14888__p0
        (part_ids[13], part_ids[15]), # q12 ivod_11483__p1 + ivod_14888__p1
    ]

    items: list[dict[str, Any]] = []
    for i, (pid_a, pid_b) in enumerate(pairs):
        c1 = rep_chunk[pid_a]
        c2 = rep_chunk[pid_b]
        # Candidate distractors: parts from other sids
        cand_dists = [
            rep_chunk[pid]
            for pid in part_ids
            if rep_chunk[pid]["sid"] not in (c1["sid"], c2["sid"])
        ]

        # Try candidate chunks for pid_a/pid_b if needed
        best_q = None
        best_terms: list[str] = []
        best_dists: list[dict[str, Any]] = []

        t1_list = extract_salient_terms(c1["text"])[:4]
        t2_list = extract_salient_terms(c2["text"])[:4]
        prompts_to_try = [
            (
                "請根據以下兩段會議片段，設計一個繁體中文跨片段比較問題（單一行、30到50字、以問號結尾）。\n"
                "嚴格規定：\n"
                "1. 必須同時包含片段A與片段B中的具體人名、公司/機構、法條或數字（例如："
                f"片段A可提及「{'、'.join(t1_list[:2])}」，片段B可提及「{'、'.join(t2_list[:2])}」）。\n"
                "2. 禁止使用「討論了什麼主題」、「兩項議題分別是」、「討論的重點為何」、「兩會議分別討論了什麼」等空泛問法。\n\n"
                f"片段A：\n{c1['text']}\n\n片段B：\n{c2['text']}\n\n問題："
            ),
            (
                "請寫一個單行繁體中文問題（不超過50字），詢問片段A中的具體對象/數據（如"
                f"{'、'.join(t1_list[:2])}）與片段B中的具體對象/數據（如{'、'.join(t2_list[:2])}）各自提到什麼內容或規定？\n"
                "禁止空泛提問，必須原字出現上述專有名詞或數字。\n\n"
                f"片段A：\n{c1['text']}\n\n片段B：\n{c2['text']}\n\n問題："
            ),
        ]

        for qp in prompts_to_try:
            q_cand = gen_q(qp)
            # Filter distractors that have 0 occurrences of target terms
            q_terms = sorted(set(question_terms_in_chunk(q_cand, c1["text"]) + question_terms_in_chunk(q_cand, c2["text"])), key=len, reverse=True)
            q_terms = [t for t in q_terms if len(t) >= 2]
            clean_dists = [
                dc for dc in cand_dists
                if not any(t in dc["text"] for t in q_terms)
            ][:3]
            if len(clean_dists) == 3:
                ok, terms, reason = is_valid_concrete_question(q_cand, c1["text"], c2["text"], clean_dists)
                if ok:
                    best_q = q_cand
                    best_terms = terms
                    best_dists = clean_dists
                    break
                else:
                    print(f"  [pair {i}] rejected ({reason}): {q_cand}")
            else:
                print(f"  [pair {i}] not enough clean distractors ({len(clean_dists)}/3) for: {q_cand}")

        if best_q is None:
            # Deterministic entity-grounded template fallback (still 0% LoRA involvement)
            e1 = t1_list[0]
            e2 = t2_list[0]
            best_q = f"會議中針對「{e1}」與「{e2}」分別提出了哪些具體數據、規定或做法？"
            best_terms = [e1, e2]
            best_dists = [
                dc for dc in cand_dists
                if not any(t in dc["text"] for t in best_terms)
            ][:3]
            ok, best_terms, reason = is_valid_concrete_question(best_q, c1["text"], c2["text"], best_dists)
            assert ok and len(best_dists) == 3, f"Fallback failed for pair {i}: {reason}"

        print(f"  [pair {i}] PASS: {best_q} | terms={best_terms}")

        # Answerable item: [c1, c2] + best_dists (gold_citations=["M1", "M2"])
        items.append(
            {
                "id": f"fixed_rag_ans_{i}",
                "pair_id": i,
                "answerable": True,
                "query": best_q,
                "target_terms": best_terms,
                "gold_citations": ["M1", "M2"],
                "chunks": [c1, c2] + best_dists,
            }
        )
        # Unanswerable chunk-drop trap: ONLY best_dists (c1 and c2 dropped!)
        items.append(
            {
                "id": f"fixed_rag_abstain_{i}",
                "pair_id": i,
                "answerable": False,
                "query": best_q,
                "target_terms": best_terms,
                "gold_citations": [],
                "chunks": best_dists,
            }
        )

    assert len(items) == 16
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps({"n": len(items), "items": items}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(items)} fixed RAG_QA dev items to {OUT_PATH}")


if __name__ == "__main__":
    main()
