#!/usr/bin/env python3
"""v8 Day 4b Step 1: Targeted Multi-Mode Low-LR BF16 Polish on GPU 1.

Starts from ~/.cache/v8_day4/v8_winner_lora_adapter/ and trains strictly on
train-only data (zero overlap with fixed_rag_dev16, Check A, Check B-11,
Check B-20, dev_summary_brief_500/dev_title, and sealed v8/v6/v5 test splits).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import random
import re
import shutil
import sys
import time
from typing import Any

REPO_ROOT = pathlib.Path("/home/luigi/orca/workspaces/meeting-summarizer/v8-day1-eval-scrubber")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, "/media/big-disk-2/bolt/tmp/s12_rag_rl")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from askengine_reward import score_response
from eval.qa_score_v8 import validate_brief_compliance
from eval.title_rag_v8 import detect_abstention, extract_rag_citations

BASE_MODEL = "/media/big-disk-2/bolt/bf16"
DAY2_DIR = pathlib.Path("/media/big-disk-2/bolt/tmp/v8_day2")
DAY1_DIR = DAY2_DIR / "day1_teacher"
DATASET_PATH = DAY2_DIR / "v8_day2_sft_dataset.jsonl"
DATA_DIR = pathlib.Path("/home/luigi/meeting-summarizer/data")
V5_N32K_DIR = DATA_DIR / "v5/n32k"

START_ADAPTER = pathlib.Path.home() / ".cache" / "v8_day4" / "v8_winner_lora_adapter"
FIXED_RAG_DEV16 = pathlib.Path.home() / ".cache" / "v8_day4" / "fixed_rag_dev16.json"
PROBE11_JSON = pathlib.Path("/media/big-disk-2/bolt/tmp/s12_qdef_eval/g1f1sp_title_rag_check.json")
DEV20_JSON = pathlib.Path("/media/big-disk-2/bolt/tmp/s12_rag_rl/data/dev_rag_20.json")
ASK_WS_PATH = pathlib.Path("/media/big-disk-2/bolt/tmp/s12_rag_rl/data/warmstart_sft.jsonl")
ASK_RL_PATH = pathlib.Path("/media/big-disk-2/bolt/tmp/s12_rag_rl/data/rl_train.jsonl")

CACHE_DIR = pathlib.Path.home() / ".cache" / "v8_day4b"
CKPT_DIR = CACHE_DIR / "stage4b_ckpts"

MAX_SEQ_LEN = 20480
CHECK_A_SIDS = {
    "ivod_17156",
    "ivod_16555",
    "ivod_15770",
    "ivod_15354",
    "ivod_16295",
    "moneyshow_20260616",
    "alimeeting_R0014_M0093",
}


def check_disk_guards(min_free_gb: float = 50.0) -> tuple[float, float]:
    root_gb = shutil.disk_usage("/").free / (1024 ** 3)
    bd2_gb = shutil.disk_usage("/media/big-disk-2").free / (1024 ** 3)
    if root_gb < min_free_gb:
        raise RuntimeError(f"Root disk guard triggered: {root_gb:.1f} GB < {min_free_gb} GB")
    if bd2_gb < min_free_gb:
        raise RuntimeError(f"/media/big-disk-2 disk guard triggered: {bd2_gb:.1f} GB < {min_free_gb} GB")
    return root_gb, bd2_gb


def norm_snip(text: str) -> str:
    s = re.sub(r"^\[\[\d+\]\][^\n]*\n?", "", text.strip())
    s = re.sub(r"^S\d+:\s*", "", s)
    s = re.sub(r"\s+", "", s)
    return s[:64]


def load_all_exclusions() -> dict[str, set[str]]:
    """Load all eval and sealed-test exclusions WITHOUT reading data/{v8,v6,v5}test/ directly."""
    manifest = json.loads((DAY1_DIR / "manifest_track_b_v2_scrubbed_sha256.json").read_text(encoding="utf-8"))
    v8_sids = set(manifest["split"]["v8test_sids"])

    m6 = json.loads((DATA_DIR / "ivod_v6test_manifest.json").read_text(encoding="utf-8"))
    v6_sids = {
        f"ivod_{s['ivod_id']}"
        for s in m6.get("sessions", [])
        if isinstance(s, dict) and "ivod_id" in s
    }

    v5_dev_and_test: set[str] = set()
    for name in (
        "split_v2.json",
        "split.json",
        "split_a4test.json",
        "split_ali20.json",
        "split_msdev.json",
        "split_rt_heldout38.json",
        "split_rt_dev.json",
        "split_rt_quick12.json",
    ):
        p = DATA_DIR / name
        if p.exists():
            obj = json.loads(p.read_text(encoding="utf-8"))
            for k in ("heldout", "test", "val", "dev"):
                if k in obj and isinstance(obj[k], list):
                    for item in obj[k]:
                        sid = item if isinstance(item, str) else item.get("session") or item.get("id") or ""
                        if sid:
                            v5_dev_and_test.add(sid.split("__p")[0])

    for sub in ("tali", "ta4", "tivod", "tms", "ali20", "msdev", "msdev3", "q12"):
        sub_dir = V5_N32K_DIR / sub
        if sub_dir.exists():
            for p in sub_dir.rglob("*.txt"):
                v5_dev_and_test.add(p.stem.split("__p")[0])

    # fixed_rag_dev16
    rag16_items = json.loads(FIXED_RAG_DEV16.read_text(encoding="utf-8"))["items"]
    rag16_sids = {c["sid"].split("__p")[0] for it in rag16_items for c in it["chunks"]}
    rag16_qids = {it["id"] for it in rag16_items}
    rag16_qs = {it["query"].strip() for it in rag16_items}
    rag16_snips = {norm_snip(c["text"]) for it in rag16_items for c in it["chunks"] if len(norm_snip(c["text"])) >= 20}

    # Check B-11 & Check B-20
    b11_items = json.loads(PROBE11_JSON.read_text(encoding="utf-8"))["check_b"]
    b20_items = json.loads(DEV20_JSON.read_text(encoding="utf-8"))
    b_sids: set[str] = set()
    b_qids: set[str] = set()
    b_qs: set[str] = set()
    b_snips: set[str] = set()
    for q in b11_items + b20_items:
        b_qids.add(q["id"])
        b_qs.add(q["question"].strip())
        if q.get("meeting_id"):
            for m in str(q["meeting_id"]).split("+"):
                if m and m != "none":
                    b_sids.add(m.split("__p")[0])
        for ex in q.get("excerpts", []):
            ns = norm_snip(ex)
            if len(ns) >= 20:
                b_snips.add(ns)

    all_excl_sids = (v8_sids | v6_sids | v5_dev_and_test | rag16_sids | b_sids | CHECK_A_SIDS) - {"", "none"}
    all_excl_qids = rag16_qids | b_qids
    all_excl_qs = rag16_qs | b_qs
    all_excl_snips = rag16_snips | b_snips

    return {
        "v8_sids": v8_sids,
        "v6_sids": v6_sids,
        "v5_dev_and_test": v5_dev_and_test,
        "rag16_sids": rag16_sids,
        "b_sids": b_sids,
        "check_a_sids": CHECK_A_SIDS,
        "all_sids": all_excl_sids,
        "all_qids": all_excl_qids,
        "all_qs": all_excl_qs,
        "all_snips": all_excl_snips,
    }


def extract_row_sids(row: dict[str, Any]) -> set[str]:
    sids: set[str] = set()
    for s in row.get("sids", []):
        if s and s != "none":
            sids.add(str(s).split("__p")[0])
    pid = row.get("part_id", "")
    if pid and pid != "none":
        sids.add(str(pid).split("__p")[0])
    mid = row.get("meeting_id", "")
    if mid and mid != "none":
        for m in str(mid).split("+"):
            if m and m != "none":
                sids.add(m.split("__p")[0])
    return sids


def extract_row_snips(row: dict[str, Any]) -> set[str]:
    snips: set[str] = set()
    for ex in row.get("excerpts", []):
        ns = norm_snip(ex)
        if len(ns) >= 20:
            snips.add(ns)
    return snips


def assert_strict_zero_overlap(rows: list[dict[str, Any]], excl: dict[str, set[str]]) -> dict[str, int]:
    sid_ov_v8 = sid_ov_v6 = sid_ov_v5 = sid_ov_eval = 0
    qid_ov = q_ov = snip_ov = 0
    for r in rows:
        rsids = extract_row_sids(r)
        sid_ov_v8 += len(rsids & excl["v8_sids"])
        sid_ov_v6 += len(rsids & excl["v6_sids"])
        sid_ov_v5 += len(rsids & excl["v5_dev_and_test"])
        sid_ov_eval += len(rsids & (excl["rag16_sids"] | excl["b_sids"] | excl["check_a_sids"]))
        if r.get("id", "") in excl["all_qids"]:
            qid_ov += 1
        qtxt = (r.get("question") or r.get("query") or "").strip()
        if qtxt and qtxt in excl["all_qs"]:
            q_ov += 1
        if extract_row_snips(r) & excl["all_snips"]:
            snip_ov += 1

    counts = {
        "v8test_sid_ov": sid_ov_v8,
        "v6test_sid_ov": sid_ov_v6,
        "v5_dev_test_sid_ov": sid_ov_v5,
        "eval_sid_ov": sid_ov_eval,
        "qid_ov": qid_ov,
        "question_ov": q_ov,
        "snippet_ov": snip_ov,
    }
    assert all(v == 0 for v in counts.values()), f"ZERO-OVERLAP ASSERTION FAILED: {counts}"
    print(f"STRICT ZERO-OVERLAP ASSERTION PASS: {counts}", flush=True)
    return counts


def select_day4b_rows(
    v8_raw: list[dict[str, Any]],
    ask_ws: list[dict[str, Any]],
    ask_rl: list[dict[str, Any]],
    excl: dict[str, set[str]],
    seed: int = 404,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)

    # 1. Clean v8 SUMMARY_BRIEF_500 strictly filtered:
    #    compliant, <= 475c, <= 2 commas (safety margin under <= 3), <= 6 ts with >= 60s spacing
    by_part: dict[str, list[tuple[tuple[int, int, int], dict[str, Any]]]] = collections.defaultdict(list)
    seen_brief_comp: set[str] = set()
    for r in v8_raw:
        if r["mode"] != "SUMMARY_BRIEF_500":
            continue
        if extract_row_sids(r) & excl["all_sids"]:
            continue
        comp = validate_brief_compliance(r["completion"])
        if (
            comp.compliant
            and comp.stripped_chars <= 475
            and comp.max_commas_per_sentence <= 2
            and 1 <= comp.heading_count <= 3
            and comp.timestamp_count <= 6
            and comp.spacing_ok
            and not comp.has_pseudo_bullets
            and not comp.has_trailing_list
        ):
            sig = r["completion"].strip()
            if sig in seen_brief_comp:
                continue
            seen_brief_comp.add(sig)
            pid = r.get("part_id", r["id"])
            rank_key = (
                comp.max_commas_per_sentence,
                max(0, comp.stripped_chars - 455),
                abs(comp.stripped_chars - 405),
            )
            by_part[pid].append((rank_key, r))

    brief_rows: list[dict[str, Any]] = []
    ivod_extra = 0
    for pid, cands in sorted(by_part.items()):
        cands.sort(key=lambda x: x[0])
        # Keep up to 2 distinct clean <=2-comma completions per part (gives ~34% BRIEF share)
        take = cands[:2]
        for _, r in take:
            brief_rows.append({
                "id": r["id"],
                "mode": "SUMMARY_BRIEF_500",
                "messages": [{"role": "user", "content": r["prompt"]}],
                "completion": r["completion"],
                "masked_spans": r.get("masked_spans") or [],
                "sids": r.get("sids", []),
                "part_id": pid,
                "is_v8_prompt": True,
            })
        if "ivod" in pid:
            ivod_extra += len(take)

    # 2. Clean v8 TITLE rows
    title_pool = [
        r for r in v8_raw
        if r["mode"] == "TITLE" and not (extract_row_sids(r) & excl["all_sids"])
    ]
    rng.shuffle(title_pool)
    selected_titles = [
        {
            "id": r["id"],
            "mode": "TITLE",
            "messages": [{"role": "user", "content": r["prompt"]}],
            "completion": r["completion"],
            "masked_spans": r.get("masked_spans") or [],
            "sids": r.get("sids", []),
            "part_id": r.get("part_id", ""),
            "is_v8_prompt": True,
        }
        for r in title_pool[:48]
    ]

    # 3. Clean v8 RAG_QA rows rebalanced to ~70% answerable / ~30% abstention
    v8_rag_ans = [
        r for r in v8_raw
        if r["mode"] == "RAG_QA"
        and r.get("answerable") is True
        and len(extract_rag_citations(r["completion"])) >= 1
        and not detect_abstention(r["completion"])[0]
        and not (extract_row_sids(r) & excl["all_sids"])
    ]
    v8_rag_unans = [
        r for r in v8_raw
        if r["mode"] == "RAG_QA"
        and r.get("answerable") is False
        and len(extract_rag_citations(r["completion"])) == 0
        and detect_abstention(r["completion"])[0]
        and not (extract_row_sids(r) & excl["all_sids"])
    ]
    rng.shuffle(v8_rag_ans)
    rng.shuffle(v8_rag_unans)
    n_v8_ans = min(len(v8_rag_ans), 112)
    n_v8_unans = min(len(v8_rag_unans), 48)
    selected_v8_rag = [
        {
            "id": r["id"],
            "mode": "RAG_QA",
            "answerable": r.get("answerable"),
            "messages": [{"role": "user", "content": r["prompt"]}],
            "completion": r["completion"],
            "masked_spans": r.get("masked_spans") or [],
            "sids": r.get("sids", []),
            "part_id": r.get("part_id", ""),
            "is_v8_prompt": True,
        }
        for r in (v8_rag_ans[:n_v8_ans] + v8_rag_unans[:n_v8_unans])
    ]

    # 4. Prime Minutes AskEngine [[k]] train-only rows (~75% answerable / ~25% abstention)
    #    Strictly filtered for zero overlap with all eval & sealed sets, and deduplicated by question.
    ask_candidates = ask_ws + ask_rl
    seen_q: set[str] = set()
    ask_by_type: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    dropped_overlap = 0
    for r in ask_candidates:
        if extract_row_sids(r) & excl["all_sids"]:
            dropped_overlap += 1
            continue
        if r.get("id", "") in excl["all_qids"]:
            dropped_overlap += 1
            continue
        qtxt = r.get("question", "").strip()
        if not qtxt or qtxt in excl["all_qs"] or qtxt in seen_q:
            if qtxt in excl["all_qs"]:
                dropped_overlap += 1
            continue
        if extract_row_snips(r) & excl["all_snips"]:
            dropped_overlap += 1
            continue
        demo = (r.get("demo_answer") or "").strip()
        if not demo:
            continue
        # Verify demo_answer passes citation/abstention hygiene
        sc = score_response(r, demo, eos=True)
        is_abs = len(r.get("gold_indices", [])) == 0
        if is_abs:
            if sc["cites_double"] or sc["cites_single"] or sc["has_escaped"]:
                continue
        else:
            if set(sc["cites_double"]) != set(r["gold_indices"]) or sc["cites_single"] or sc["has_escaped"]:
                continue
        seen_q.add(qtxt)
        ask_by_type[r["type"]].append(
            {
                "id": r["id"],
                "mode": "ASKENGINE_RAG",
                "ask_type": r["type"],
                "lang": r["lang"],
                "answerable": not is_abs,
                "messages": [
                    {"role": "system", "content": r["system"]},
                    {"role": "user", "content": r["user"]},
                ],
                "completion": demo,
                "masked_spans": [],
                "meeting_id": r.get("meeting_id", ""),
                "question": qtxt,
                "excerpts": r.get("excerpts", []),
                "is_v8_prompt": False,
            }
        )

    for k in ask_by_type:
        rng.shuffle(ask_by_type[k])

    # Target ~200 AskEngine rows: 75% answerable (150: 54 zh_single, 54 zh_twohop, 42 en_answerable)
    # + 25% abstention (50: 34 zh_abstention, 16 en_abstention)
    sel_ask_zh_s = ask_by_type["zh_single"][:54]
    sel_ask_zh_2h = ask_by_type["zh_twohop"][:54]
    sel_ask_en_ans = ask_by_type["en_answerable"][:42]
    sel_ask_zh_abs = ask_by_type["zh_abstention"][:34]
    sel_ask_en_abs = ask_by_type["en_abstention"][:16]
    selected_ask = sel_ask_zh_s + sel_ask_zh_2h + sel_ask_en_ans + sel_ask_zh_abs + sel_ask_en_abs

    combined = brief_rows + selected_titles + selected_v8_rag + selected_ask
    rng.shuffle(combined)

    ask_ans_cnt = len(sel_ask_zh_s) + len(sel_ask_zh_2h) + len(sel_ask_en_ans)
    ask_abs_cnt = len(sel_ask_zh_abs) + len(sel_ask_en_abs)
    stats = {
        "total": len(combined),
        "brief_total": len(brief_rows),
        "brief_unique_parts": len(by_part),
        "brief_ivod_2x": ivod_extra,
        "title_total": len(selected_titles),
        "v8_rag_total": len(selected_v8_rag),
        "v8_rag_ans": n_v8_ans,
        "v8_rag_unans": n_v8_unans,
        "v8_rag_ans_pct": round(100.0 * n_v8_ans / max(1, len(selected_v8_rag)), 1),
        "ask_total": len(selected_ask),
        "ask_ans": ask_ans_cnt,
        "ask_abs": ask_abs_cnt,
        "ask_ans_pct": round(100.0 * ask_ans_cnt / max(1, len(selected_ask)), 1),
        "ask_breakdown": {
            "zh_single": len(sel_ask_zh_s),
            "zh_twohop": len(sel_ask_zh_2h),
            "en_answerable": len(sel_ask_en_ans),
            "zh_abstention": len(sel_ask_zh_abs),
            "en_abstention": len(sel_ask_en_abs),
        },
        "ask_dropped_overlap": dropped_overlap,
    }
    print("Day 4b train mix:", json.dumps(stats, indent=2), flush=True)
    return combined, stats


def build_tokenized_example(row: dict[str, Any], tok: Any) -> dict[str, Any]:
    prompt_str = tok.apply_chat_template(
        row["messages"],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    full_str = tok.apply_chat_template(
        row["messages"] + [{"role": "assistant", "content": row["completion"]}],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    prompt_ids_only = tok(prompt_str, add_special_tokens=False)["input_ids"]
    full_enc = tok(full_str, add_special_tokens=False, return_offsets_mapping=True)
    input_ids = full_enc["input_ids"]
    offsets = full_enc["offset_mapping"]

    n_prompt = len(prompt_ids_only)
    labels = [-100] * n_prompt + list(input_ids[n_prompt:])

    masked_spans = row.get("masked_spans") or []
    masked_tok_count = 0
    if masked_spans:
        comp_start_char = full_str.find(row["completion"], max(0, len(prompt_str) - 10))
        if comp_start_char >= 0:
            abs_spans = [(comp_start_char + s, comp_start_char + e) for s, e in masked_spans]
            for idx in range(n_prompt, len(input_ids)):
                t_start, t_end = offsets[idx]
                if t_end <= t_start:
                    continue
                for s_abs, e_abs in abs_spans:
                    if t_start < e_abs and t_end > s_abs:
                        labels[idx] = -100
                        masked_tok_count += 1
                        break

    was_truncated = False
    if len(input_ids) > MAX_SEQ_LEN:
        was_truncated = True
        prompt_ids = input_ids[:n_prompt]
        comp_ids = input_ids[n_prompt:]
        comp_labels = labels[n_prompt:]
        keep_prompt = MAX_SEQ_LEN - len(comp_ids)
        assert keep_prompt >= 512, f"keep_prompt={keep_prompt} < 512 for {row['id']}"
        head_k = keep_prompt // 2
        tail_k = keep_prompt - head_k
        kept_prompt_ids = prompt_ids[:head_k] + prompt_ids[n_prompt - tail_k : n_prompt]
        input_ids = kept_prompt_ids + comp_ids
        labels = [-100] * len(kept_prompt_ids) + comp_labels
    else:
        kept_prompt_ids = input_ids[:n_prompt]

    tail_16 = tok.decode(kept_prompt_ids[-16:], skip_special_tokens=False)
    assert tail_16.endswith("<turn|>\n<|turn>model\n"), f"Bad turn tag for {row['id']}: {tail_16!r}"
    if row.get("is_v8_prompt"):
        tail_128 = tok.decode(kept_prompt_ids[-128:], skip_special_tokens=False)
        assert "[任務:" in tail_128, f"Missing '[任務:' for {row['id']}: {tail_128!r}"
    assert len(input_ids) <= MAX_SEQ_LEN

    return {
        "id": row["id"],
        "mode": row["mode"],
        "input_ids": input_ids,
        "labels": labels,
        "masked_tok_count": masked_tok_count,
        "was_truncated": was_truncated,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-adapter", default=str(START_ADAPTER))
    ap.add_argument("--out-dir", default=str(CKPT_DIR))
    ap.add_argument("--brief-mult", type=int, default=1, help="Repeat clean BRIEF rows N times")
    ap.add_argument("--max-steps", type=int, default=0, help="If >0, stop after N opt steps")
    ap.add_argument("--dry-run", action="store_true", help="Only build mix & verify zero-overlap + tokenization")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--seed", type=int, default=404)
    args = ap.parse_args()

    root_gb, bd2_gb = check_disk_guards(50.0)
    print(f"Disk guards OK: root={root_gb:.1f} GB, big-disk-2={bd2_gb:.1f} GB", flush=True)

    excl = load_all_exclusions()
    v8_raw = [json.loads(ln) for ln in DATASET_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ask_ws = [json.loads(ln) for ln in ASK_WS_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ask_rl = [json.loads(ln) for ln in ASK_RL_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]

    train_rows, mix_stats = select_day4b_rows(v8_raw, ask_ws, ask_rl, excl, seed=args.seed)
    if args.brief_mult > 1:
        extra_brief = [dict(r, id=f"{r['id']}__bm{i}") for r in train_rows if r["mode"] == "SUMMARY_BRIEF_500" for i in range(1, args.brief_mult)]
        train_rows.extend(extra_brief)
        random.Random(args.seed + 77).shuffle(train_rows)
        mix_stats["brief_mult"] = args.brief_mult
        mix_stats["total_with_mult"] = len(train_rows)
    ov_counts = assert_strict_zero_overlap(train_rows, excl)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # Persist exact selected mix metadata (for QAT-KD calibration & auditability)
    (CACHE_DIR / "day4b_zero_overlap_audit.json").write_text(
        json.dumps({"mix_stats": mix_stats, "overlap_counts": ov_counts}, indent=2),
        encoding="utf-8",
    )

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    t0 = time.time()
    exs = []
    max_len = 0
    trunc_cnt = 0
    for r in train_rows:
        ex = build_tokenized_example(r, tok)
        if any(x != -100 for x in ex["labels"]):
            exs.append(ex)
            max_len = max(max_len, len(ex["input_ids"]))
            if ex["was_truncated"]:
                trunc_cnt += 1
    print(f"Tokenized {len(exs)} examples (max={max_len}, trunc={trunc_cnt}) in {time.time()-t0:.1f}s", flush=True)

    if args.dry_run:
        print("DRY-RUN COMPLETE.")
        return

    torch.set_num_threads(4)
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"Expected 1 visible GPU (CUDA_VISIBLE_DEVICES=1), got {torch.cuda.device_count()}")

    ckpt_dir = pathlib.Path(args.out_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    steps_per_ep = math.ceil(len(exs) / args.grad_accum)
    total_opt_steps = steps_per_ep * args.epochs
    if args.max_steps > 0:
        total_opt_steps = min(total_opt_steps, args.max_steps)
    ckpt_steps = {
        max(1, total_opt_steps // 2): ckpt_dir / "ckpt_mid",
    }
    ckpt_end = ckpt_dir / "ckpt_end"
    print(
        f"Stage 4b-SFT: start={args.start_adapter}, items={len(exs)}, epochs={args.epochs}, grad_accum={args.grad_accum}, "
        f"opt_steps={total_opt_steps}, lr={args.lr}, ckpt_steps={list(ckpt_steps.keys())}",
        flush=True,
    )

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

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = PeftModel.from_pretrained(model, str(args.start_adapter), is_trainable=True)
    model.to("cuda")
    model.print_trainable_parameters()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    def lr_lambda(step: int) -> float:
        if step < args.warmup:
            return float(step + 1) / float(max(1, args.warmup))
        progress = float(step - args.warmup) / float(max(1, total_opt_steps - args.warmup))
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cosine_decay

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    model.train()
    optimizer.zero_grad(set_to_none=True)

    opt_step = 0
    running_loss = 0.0
    accum_count = 0
    step_losses: list[float] = []
    mode_losses: dict[str, list[float]] = collections.defaultdict(list)
    t_train = time.time()

    for ep in range(args.epochs):
        ep_exs = list(exs)
        if ep > 0:
            random.Random(args.seed + ep).shuffle(ep_exs)
        for idx, ex in enumerate(ep_exs, start=1):
            input_ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device="cuda")
            labels = torch.tensor([ex["labels"]], dtype=torch.long, device="cuda")
            positions = (labels[0, 1:] != -100).nonzero().squeeze(-1)

            if positions.numel() > 0:
                out = model(input_ids=input_ids, logits_to_keep=positions, use_cache=False)
                logits = out.logits[0].float()
                loss = torch.nn.functional.cross_entropy(logits, labels[0, positions + 1], reduction="mean")
                assert not torch.isnan(loss) and not torch.isinf(loss), f"NaN/Inf loss on {ex['id']}"
                (loss / args.grad_accum).backward()
                l_val = float(loss.item())
                running_loss += l_val
                accum_count += 1
                mode_losses[ex["mode"]].append(l_val)
                del out, logits, loss
                if len(ex["input_ids"]) > 16384:
                    torch.cuda.empty_cache()

            if idx % args.grad_accum == 0 or idx == len(ep_exs):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                cur_lr = scheduler.get_last_lr()[0]
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                avg_l = running_loss / max(1, accum_count)
                step_losses.append(avg_l)
                running_loss = 0.0
                accum_count = 0
                peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
                if opt_step % 10 == 0 or opt_step == 1 or opt_step in ckpt_steps or opt_step == total_opt_steps:
                    print(
                        f"  [4b-SFT] step {opt_step}/{total_opt_steps} | loss={avg_l:.4f} | "
                        f"lr={cur_lr:.2e} | peak_vram={peak_mb:.0f} MB | elapsed={time.time()-t_train:.1f}s",
                        flush=True,
                    )

                if opt_step in ckpt_steps:
                    dst = ckpt_steps[opt_step]
                    if dst.exists():
                        shutil.rmtree(dst)
                    dst.mkdir(parents=True, exist_ok=True)
                    model.save_pretrained(str(dst))
                    tok.save_pretrained(str(dst))
                    print(f"  [4b-SFT] Saved checkpoint to {dst}", flush=True)
                if args.max_steps > 0 and opt_step >= total_opt_steps:
                    break
        if args.max_steps > 0 and opt_step >= total_opt_steps:
            break

    if ckpt_end.exists():
        shutil.rmtree(ckpt_end)
    ckpt_end.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_end))
    tok.save_pretrained(str(ckpt_end))
    print(f"  [4b-SFT] Saved end checkpoint to {ckpt_end}", flush=True)

    root_gb_end, bd2_gb_end = check_disk_guards(50.0)
    summary = {
        "stage": "4b-SFT",
        "start_adapter": str(args.start_adapter),
        "lr": args.lr,
        "min_lr": args.lr * args.min_lr_ratio,
        "epochs": args.epochs,
        "opt_steps": opt_step,
        "initial_loss": round(step_losses[0], 4) if step_losses else None,
        "final_loss": round(step_losses[-1], 4) if step_losses else None,
        "mode_mean_losses": {m: round(sum(v) / len(v), 4) for m, v in mode_losses.items() if v},
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        "elapsed_s": round(time.time() - t_train, 1),
        "root_free_gb": round(root_gb_end, 2),
        "bd2_free_gb": round(bd2_gb_end, 2),
        "mix_stats": mix_stats,
        "overlap_counts": ov_counts,
        "checkpoints": [str(p) for p in ckpt_steps.values()] + [str(ckpt_end)],
    }
    (CACHE_DIR / "stage4b_sft_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("STAGE 4b-SFT COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
