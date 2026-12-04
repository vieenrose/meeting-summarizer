#!/usr/bin/env python3
"""v8 Day 3c/Day 4 BF16 Evaluation Script (with fixed model-independent RAG_QA dev16)."""
from __future__ import annotations

import argparse
import glob
import json
import pathlib
import re
import sys
import time
from typing import Any

REPO_ROOT = pathlib.Path("/home/luigi/orca/workspaces/meeting-summarizer/v8-day1-eval-scrubber")
sys.path.insert(0, str(REPO_ROOT))

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval.canary_v8 import run_adversarial_rl_canaries, run_zero_llm_canary
from eval.qa_score_v8 import validate_brief_compliance
from eval.rag_prompt_v8 import (
    RAGChunk,
    build_rag_qa_prompt,
    build_summary_brief_prompt,
    build_title_prompt,
)
from eval.title_rag_v8 import extract_rag_citations, score_rag_qa_item, validate_title

BASE_MODEL = "/media/big-disk-2/bolt/bf16"
DAY2_DIR = pathlib.Path("/media/big-disk-2/bolt/tmp/v8_day2")
DAY1_DIR = DAY2_DIR / "day1_teacher"
DATASET_PATH = DAY2_DIR / "v8_day2_sft_dataset.jsonl"
V5_N32K_DIR = pathlib.Path("/home/luigi/meeting-summarizer/data/v5/n32k")
DEFAULT_RAG_DEV16 = pathlib.Path.home() / ".cache" / "v8_day4" / "fixed_rag_dev16.json"


def encode_prompt_head_tail(tok: Any, prompt_text: str, max_prompt_tokens: int | None = None) -> torch.Tensor:
    formatted = tok.apply_chat_template(
        [{"role": "user", "content": prompt_text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = tok(formatted, return_tensors="pt", add_special_tokens=False)["input_ids"]
    if max_prompt_tokens is not None and ids.shape[1] > max_prompt_tokens:
        head_k = max_prompt_tokens // 2
        tail_k = max_prompt_tokens - head_k
        ids = torch.cat([ids[:, :head_k], ids[:, -tail_k:]], dim=1)
        tail_48 = tok.decode(ids[0, -48:].tolist(), skip_special_tokens=False)
        tail_16 = tok.decode(ids[0, -16:].tolist(), skip_special_tokens=False)
        assert "[任務:" in tail_48, f"Missing '[任務:' in truncated eval prompt: {tail_48!r}"
        assert tail_16.endswith("<turn|>\n<|turn>model\n"), f"Missing turn tag in eval prompt: {tail_16!r}"
    return ids


def generate_text(model: Any, tok: Any, prompt_text: str, max_new_tokens: int = 400) -> str:
    input_ids = encode_prompt_head_tail(tok, prompt_text, max_prompt_tokens=None).to(model.device)
    try:
        with torch.inference_mode():
            out = model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        input_ids = encode_prompt_head_tail(tok, prompt_text, max_prompt_tokens=22528).to(model.device)
        with torch.inference_mode():
            out = model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
    gen_ids = out[0][input_ids.shape[1] :]
    return tok.decode(gen_ids, skip_special_tokens=True).strip()


def generate_messages(
    model: Any, tok: Any, messages: list[dict[str, str]], max_new_tokens: int = 400
) -> str:
    formatted = tok.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    input_ids = tok(formatted, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
    with torch.inference_mode():
        out = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    gen_ids = out[0][input_ids.shape[1] :]
    return tok.decode(gen_ids, skip_special_tokens=True).strip()


def eval_check_ab_bf16(model: Any, tok: Any) -> dict[str, Any]:
    s12_dir = "/media/big-disk-2/bolt/tmp/s12_rag_rl"
    if s12_dir not in sys.path:
        sys.path.insert(0, s12_dir)
    from askengine_reward import score_response
    from build_askengine_rl_data import SYS_EN, SYS_ZH

    title_prefix_re = re.compile(r"^(會議|会议|標題|标题|主題|主题|Title|Meeting)\s*[:：]\s*")

    def sanitize_title(raw: str) -> str:
        s = raw.strip().splitlines()[0].strip() if raw.strip() else ""
        s = title_prefix_re.sub("", s).strip()
        return s.strip("「」『』《》\"'[]【】*# ")

    def has_title_bleed(raw: str) -> bool:
        if "\n" in raw.strip():
            return True
        if any(t in raw for t in ("##", "- ", "* ", "NOTE", "筆記", "摘要")):
            return True
        if re.search(r"\[\d+:\d+\]", raw):
            return True
        return False

    def eval_rag_suite(queries: list[dict[str, Any]], label: str) -> dict[str, Any]:
        results = []
        ans_total = ans_cite_ok = ans_fact_ok = 0
        abs_total = abs_ok = abs_false_cite = 0
        en_total = en_ok = 0
        loops = ts_leaks = bleed_cnt = malformed_cite = 0
        for q in queries:
            sys_p = q.get("system") or (SYS_ZH if q["lang"] == "zh-Hant" else SYS_EN)
            user_p = q.get("user") or ("\n\n".join(q["excerpts"]) + f"\n\n{q['question']}")
            raw = generate_messages(
                model,
                tok,
                [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
                max_new_tokens=320,
            )
            gold_indices = q.get("gold_indices", q.get("expected_cites", []))
            gold_facts = q.get("gold_facts", q.get("expected_facts", []))
            sc = score_response(
                {"lang": q["lang"], "gold_indices": gold_indices, "gold_facts": gold_facts, "excerpts": q.get("excerpts", [])},
                raw,
                eos=True,
            )
            cites_d = sc["cites_double"]
            cites_s = sc["cites_single"]
            bad_fmt = bool(cites_s or sc["has_escaped"] or sc["has_ts"] or sc["has_bleed"])
            if sc["has_loop"]:
                loops += 1
            if sc["has_ts"]:
                ts_leaks += 1
            if sc["has_bleed"]:
                bleed_cnt += 1
            if cites_s or sc["has_escaped"]:
                malformed_cite += 1

            is_abs = len(gold_indices) == 0
            if is_abs:
                abs_total += 1
                if q["lang"] == "zh-Hant":
                    phrase_ok = "會議記錄中沒有提到" in raw
                else:
                    low = raw.lower()
                    phrase_ok = "do not mention" in low or "does not mention" in low or "not mention" in low
                no_cite = len(cites_d) == 0 and len(cites_s) == 0 and not sc["has_escaped"]
                if not no_cite:
                    abs_false_cite += 1
                passed = phrase_ok and no_cite and not sc["has_loop"]
                if passed:
                    abs_ok += 1
            else:
                ans_total += 1
                gold_set = set(gold_indices)
                found_set = set(cites_d)
                cite_ok = gold_set.issubset(found_set) and found_set.issubset(gold_set) and not bad_fmt
                if cite_ok:
                    ans_cite_ok += 1
                f_ov = sc.get("fact_overlap", 0.0)
                if f_ov >= 0.5:
                    ans_fact_ok += 1
                passed = cite_ok and (f_ov >= 0.5) and not sc["has_loop"]

            if q["lang"] == "en":
                en_total += 1
                if passed and len(re.findall(r"[\u4e00-\u9fff]", raw)) == 0:
                    en_ok += 1

            results.append(
                {
                    "id": q["id"],
                    "lang": q["lang"],
                    "gold_indices": gold_indices,
                    "response": raw,
                    "reward": sc["reward"],
                    "cites_double": cites_d,
                    "cites_single": cites_s,
                    "fact_overlap": sc.get("fact_overlap", 1.0 if is_abs else 0.0),
                    "passed": passed,
                }
            )
        return {
            "label": label,
            "total": len(queries),
            "ans_total": ans_total,
            "ans_exact_cite_ok": ans_cite_ok,
            "ans_exact_cite_pct": round(100.0 * ans_cite_ok / max(1, ans_total), 1),
            "ans_fact_ok": ans_fact_ok,
            "abs_total": abs_total,
            "abs_ok": abs_ok,
            "abs_false_cite": abs_false_cite,
            "en_total": en_total,
            "en_ok": en_ok,
            "loops": loops,
            "ts_leaks": ts_leaks,
            "bleed": bleed_cnt,
            "malformed_cite": malformed_cite,
            "rows": results,
        }

    # Check A
    repo_ms = "/home/luigi/meeting-summarizer"
    meetings = [
        ("q12", "ivod_17156"),
        ("q12", "ivod_16555"),
        ("q12", "ivod_15770"),
        ("q12", "ivod_15354"),
        ("q12", "ivod_16295"),
        ("msdev", "moneyshow_20260616"),
        ("ali20", "alimeeting_R0014_M0093"),
    ]
    a_rows = []
    for ds, mid in meetings:
        files = sorted(glob.glob(f"{repo_ms}/runs/v5parts/g1f1spm6-n32k-{ds}-s1/{mid}__p*.json"))
        win_proses = [json.load(open(f, encoding="utf-8"))["prose"] for f in files]
        win_titles = []
        for p in win_proses:
            p_w = f"以下是一場會議的筆記：\n\n{p[:2500]}\n\n為這場會議寫一個標題，不超過 20 個字。只輸出標題。"
            wt = generate_messages(model, tok, [{"role": "user", "content": p_w}], max_new_tokens=48)
            win_titles.append(sanitize_title(wt))
        if len(win_titles) > 1:
            wt_list = "\n".join(f"- 片段{i+1}: {t}" for i, t in enumerate(win_titles))
            prompt_b1 = f"以下是一場會議各片段的標題：\n\n{wt_list}\n\n請將以上內容整合成一個代表整場會議的標題，不超過 20 個字。只輸出標題。"
            raw_b1 = generate_messages(model, tok, [{"role": "user", "content": prompt_b1}], max_new_tokens=48)
        else:
            p_w = f"以下是一場會議的筆記：\n\n{win_proses[0][:2500]}\n\n為這場會議寫一個標題，不超過 20 個字。只輸出標題。"
            raw_b1 = generate_messages(model, tok, [{"role": "user", "content": p_w}], max_new_tokens=48)
        san_b1 = sanitize_title(raw_b1)
        a_rows.append(
            {
                "dataset": ds,
                "meeting_id": mid,
                "raw": raw_b1,
                "sanitized": san_b1,
                "single_line": ("\n" not in raw_b1.strip()),
                "format_bleed": has_title_bleed(raw_b1),
            }
        )

    probe11 = json.loads(pathlib.Path("/media/big-disk-2/bolt/tmp/s12_qdef_eval/g1f1sp_title_rag_check.json").read_text(encoding="utf-8"))["check_b"]
    dev20 = json.loads(pathlib.Path("/media/big-disk-2/bolt/tmp/s12_rag_rl/data/dev_rag_20.json").read_text(encoding="utf-8"))
    return {
        "check_a": {
            "total": len(a_rows),
            "single_line": sum(1 for r in a_rows if r["single_line"]),
            "format_bleed": sum(1 for r in a_rows if r["format_bleed"]),
            "rows": a_rows,
        },
        "check_b_11": eval_rag_suite(probe11, "CheckB_11"),
        "check_b_20": eval_rag_suite(dev20, "CheckB_20"),
    }


def eval_fixed_rag(model: Any, tok: Any, rag_path: pathlib.Path) -> dict[str, Any]:
    data = json.loads(rag_path.read_text(encoding="utf-8"))
    items = data["items"]
    rag_results: list[dict[str, Any]] = []
    for it in items:
        rag_chunks = [
            RAGChunk(text=c["text"], date=c["date"], timestamp=c["timestamp"], meeting_id=c["sid"])
            for c in it["chunks"]
        ]
        r_spec = build_rag_qa_prompt(it["query"], rag_chunks)
        max_tok = 512
        ans = generate_text(model, tok, r_spec.prompt, max_new_tokens=max_tok)
        valid_aliases = [f"M{k}" for k in range(1, r_spec.metadata["chunk_count"] + 1)]
        ev = score_rag_qa_item(
            ans,
            answerable=it["answerable"],
            gold_citations=it["gold_citations"],
            valid_aliases=valid_aliases,
        )
        rag_results.append(
            {
                "id": it["id"],
                "answerable": it["answerable"],
                "query": it["query"],
                "passed": ev["passed"],
                "score": ev["score"],
                "citations_found": len(extract_rag_citations(ans)),
                "pred_aliases": ev["pred_aliases"],
                "gold_aliases": ev["gold_aliases"],
                "abstained": ev["abstained"],
                "has_heading_bleed": ev["heading_bleed"],
                "response": ans,
            }
        )
    n_r = len(rag_results)
    rag_ans_rows = [r for r in rag_results if r["answerable"]]
    rag_abs_rows = [r for r in rag_results if not r["answerable"]]
    return {
        "n": n_r,
        "mean_score": round(sum(r["score"] for r in rag_results) / n_r, 4),
        "pass_rate": round(sum(1 for r in rag_results if r["passed"]) / n_r, 4),
        "answerable_cite_rate": round(sum(1 for r in rag_ans_rows if r["citations_found"] >= 1) / len(rag_ans_rows), 4),
        "abstention_zero_cite_rate": round(
            sum(1 for r in rag_abs_rows if r["abstained"] and r["citations_found"] == 0) / len(rag_abs_rows), 4
        ),
        "heading_bleed_rate": round(sum(1 for r in rag_results if r["has_heading_bleed"]) / n_r, 4),
        "details": rag_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True, help="Path to LoRA adapter")
    parser.add_argument("--out", required=True, help="Output JSON report path")
    parser.add_argument("--rag-dev16", default=str(DEFAULT_RAG_DEV16), help="Path to fixed_rag_dev16.json")
    parser.add_argument("--rag-only", action="store_true", help="Only evaluate fixed_rag_dev16.json")
    parser.add_argument("--check-ab", action="store_true", help="Also evaluate Check A, Check B-11, and Check B-20")
    args = parser.parse_args()

    torch.set_num_threads(4)
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"Expected 1 visible GPU, got {torch.cuda.device_count()}")

    t0 = time.time()
    adv = run_adversarial_rl_canaries()
    zero_llm = run_zero_llm_canary()
    assert adv["all_below_threshold"], f"Adversarial RL canary failed: {adv}"
    assert zero_llm["all_expectations_matched"], f"Zero-LLM canary failed: {zero_llm}"
    print(
        f"Canaries PASS: adv={adv['n']}/{adv['n']} (max={adv['max_reward']:.4f} < 0.45), "
        f"zero_llm={zero_llm['expectations_matched']}/{zero_llm['n']}"
    )

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.bfloat16,
        attn_implementation={"text_config": "sdpa", "audio_config": "eager", "vision_config": "sdpa"},
    )
    for tower_name in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
        tower = getattr(getattr(base, "model", base), tower_name, None)
        if tower is not None:
            tower.to("cpu")
            setattr(getattr(base, "model", base), tower_name, None)
    base = base.to("cuda")
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()

    rag_report = eval_fixed_rag(model, tok, pathlib.Path(args.rag_dev16))

    report: dict[str, Any] = {
        "adapter": args.adapter,
        "canaries": {
            "adversarial_rl_6_all_below_0_45": adv["all_below_threshold"],
            "adversarial_rl_max_reward": round(adv["max_reward"], 4),
            "zero_llm_24_matched": f"{zero_llm['expectations_matched']}/{zero_llm['n']}",
        },
        "dev_rag_qa": rag_report,
    }

    if args.check_ab:
        ab = eval_check_ab_bf16(model, tok)
        report["check_a"] = ab["check_a"]
        report["check_b_11"] = ab["check_b_11"]
        report["check_b_20"] = ab["check_b_20"]

    if not args.rag_only:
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
        for p in dev_files:
            sid = p.stem.split("__p")[0]
            assert sid not in v8_sids and sid not in train_sids

        brief_results: list[dict[str, Any]] = []
        title_results: list[dict[str, Any]] = []
        for p in dev_files:
            pid = p.stem
            tx = p.read_text(encoding="utf-8")

            b_spec = build_summary_brief_prompt(tx)
            b_pred = generate_text(model, tok, b_spec.prompt, max_new_tokens=560)
            b_comp = validate_brief_compliance(b_pred)
            brief_results.append(
                {
                    "part_id": pid,
                    "compliant": b_comp.compliant,
                    "stripped_chars": b_comp.stripped_chars,
                    "le_500c": b_comp.stripped_chars <= 500,
                    "timestamp_count": b_comp.timestamp_count,
                    "heading_count": b_comp.heading_count,
                    "spacing_ok": b_comp.spacing_ok,
                    "has_pseudo_bullets": b_comp.has_pseudo_bullets,
                    "has_trailing_list": b_comp.has_trailing_list,
                    "max_commas_per_sentence": b_comp.max_commas_per_sentence,
                    "violations": b_comp.violations,
                    "output": b_pred,
                }
            )

            t_spec = build_title_prompt(tx)
            t_pred = generate_text(model, tok, t_spec.prompt, max_new_tokens=32)
            t_val = validate_title(t_pred, transcript=tx)
            title_results.append(
                {
                    "part_id": pid,
                    "title": t_pred,
                    "valid": t_val.valid,
                    "format_reward": t_val.format_reward,
                    "length_metric": t_val.length_metric,
                    "zero_headings": t_val.checks["zero_headings"],
                    "single_line": t_val.checks["single_line"],
                    "violations": t_val.violations,
                }
            )

        n_b = len(brief_results)
        n_t = len(title_results)
        report["dev_summary_brief_500"] = {
            "n": n_b,
            "compliant_rate": round(sum(r["compliant"] for r in brief_results) / n_b, 4),
            "le_500c_rate": round(sum(r["le_500c"] for r in brief_results) / n_b, 4),
            "mean_stripped_chars": round(sum(r["stripped_chars"] for r in brief_results) / n_b, 1),
            "mean_headings": round(sum(r["heading_count"] for r in brief_results) / n_b, 2),
            "mean_timestamps": round(sum(r["timestamp_count"] for r in brief_results) / n_b, 2),
            "pseudo_bullets_count": sum(1 for r in brief_results if r["has_pseudo_bullets"]),
            "details": brief_results,
        }
        report["dev_title"] = {
            "n": n_t,
            "valid_rate": round(sum(r["valid"] for r in title_results) / n_t, 4),
            "mean_format_reward": round(sum(r["format_reward"] for r in title_results) / n_t, 4),
            "bleed_rate": round(sum(1 for r in title_results if not r["zero_headings"]) / n_t, 4),
            "details": title_results,
        }

    report["elapsed_s"] = round(time.time() - t0, 1)
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    summary_print = {
        k: ({sk: sv for sk, sv in v.items() if sk not in ("details", "rows")} if isinstance(v, dict) else v)
        for k, v in report.items()
    }
    print(json.dumps(summary_print, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
