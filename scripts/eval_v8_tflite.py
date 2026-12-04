#!/usr/bin/env python3
"""Evaluate real .tflite server on port 8842 for v8 N=16 3-mode Exit Gate."""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time
import urllib.request
from typing import Any

REPO_ROOT = pathlib.Path("/home/luigi/orca/workspaces/meeting-summarizer/v8-day1-eval-scrubber")
sys.path.insert(0, str(REPO_ROOT))

from eval.canary_v8 import run_adversarial_rl_canaries, run_zero_llm_canary
from eval.qa_score_v8 import validate_brief_compliance
from eval.rag_prompt_v8 import (
    RAGChunk,
    build_rag_qa_prompt,
    build_summary_brief_prompt,
    build_title_prompt,
)
from eval.title_rag_v8 import extract_rag_citations, score_rag_qa_item, validate_title

DAY2_DIR = pathlib.Path("/media/big-disk-2/bolt/tmp/v8_day2")
DAY1_DIR = DAY2_DIR / "day1_teacher"
DATASET_PATH = DAY2_DIR / "v8_day2_sft_dataset.jsonl"
V5_N32K_DIR = pathlib.Path("/home/luigi/meeting-summarizer/data/v5/n32k")
DEFAULT_RAG_DEV16 = pathlib.Path.home() / ".cache" / "v8_day4" / "fixed_rag_dev16.json"
UNUSED_RE = re.compile(r"<unused\d+>")


def has_rep_loop(text: str) -> bool:
    s = re.sub(r"\s+", "", text)
    if len(s) < 60:
        return False
    # Check if any 18-char substring repeats >= 4 times
    for i in range(0, len(s) - 18, 6):
        sub = s[i : i + 18]
        if s.count(sub) >= 4:
            return True
    return False


def chat(url: str, prompt: str, max_tokens: int) -> tuple[str, dict[str, Any]]:
    payload = {
        "model": "litert",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    content = res["choices"][0]["message"]["content"].strip()
    timings = res.get("timings", {})
    return content, timings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8842")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rag-dev16", default=str(DEFAULT_RAG_DEV16))
    args = ap.parse_args()

    t0 = time.time()
    adv = run_adversarial_rl_canaries()
    zero_llm = run_zero_llm_canary()
    assert adv["all_below_threshold"], adv
    assert zero_llm["all_expectations_matched"], zero_llm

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

    prompt_toks = 0
    prompt_ms = 0.0
    pred_toks = 0
    pred_ms = 0.0
    rep_loops = 0
    unused_hits = 0

    def track_stats(txt: str, tm: dict[str, Any]) -> None:
        nonlocal prompt_toks, prompt_ms, pred_toks, pred_ms, rep_loops, unused_hits
        prompt_toks += int(tm.get("prompt_n", 0))
        prompt_ms += float(tm.get("prompt_ms", 0.0))
        pred_toks += int(tm.get("predicted_n", 0))
        pred_ms += float(tm.get("predicted_ms", 0.0))
        if has_rep_loop(txt):
            rep_loops += 1
        if UNUSED_RE.search(txt):
            unused_hits += 1

    brief_results: list[dict[str, Any]] = []
    title_results: list[dict[str, Any]] = []

    for p in dev_files:
        pid = p.stem
        tx = p.read_text(encoding="utf-8")

        b_spec = build_summary_brief_prompt(tx)
        b_pred, b_tm = chat(args.url, b_spec.prompt, max_tokens=560)
        track_stats(b_pred, b_tm)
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
                "violations": b_comp.violations,
                "output": b_pred,
            }
        )
        print(f"[BRIEF] {pid}: ok={b_comp.compliant} len={b_comp.stripped_chars} viol={b_comp.violations}", flush=True)

        t_spec = build_title_prompt(tx)
        t_pred, t_tm = chat(args.url, t_spec.prompt, max_tokens=32)
        track_stats(t_pred, t_tm)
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
        print(f"[TITLE] {pid}: ok={t_val.valid} title={t_pred!r}", flush=True)

    rag_data = json.loads(pathlib.Path(args.rag_dev16).read_text(encoding="utf-8"))
    rag_results: list[dict[str, Any]] = []
    for it in rag_data["items"]:
        rag_chunks = [
            RAGChunk(text=c["text"], date=c["date"], timestamp=c["timestamp"], meeting_id=c["sid"])
            for c in it["chunks"]
        ]
        r_spec = build_rag_qa_prompt(it["query"], rag_chunks)
        max_tok = 512
        ans, r_tm = chat(args.url, r_spec.prompt, max_tokens=max_tok)
        track_stats(ans, r_tm)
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
        print(f"[RAG] {it['id']}: score={ev['score']:.2f} pass={ev['passed']} cites={ev['pred_aliases']}", flush=True)

    n_b = len(brief_results)
    n_t = len(title_results)
    n_r = len(rag_results)
    rag_ans_rows = [r for r in rag_results if r["answerable"]]
    rag_abs_rows = [r for r in rag_results if not r["answerable"]]

    report = {
        "server_url": args.url,
        "canaries": {
            "adversarial_rl_6_all_below_0_45": adv["all_below_threshold"],
            "adversarial_rl_max_reward": round(adv["max_reward"], 4),
            "zero_llm_24_matched": f"{zero_llm['expectations_matched']}/{zero_llm['n']}",
        },
        "perf_and_health": {
            "prefill_tok_s": round(prompt_toks / max(1e-6, prompt_ms / 1000.0), 2),
            "decode_tok_s": round(pred_toks / max(1e-6, pred_ms / 1000.0), 2),
            "prompt_tokens_total": prompt_toks,
            "predicted_tokens_total": pred_toks,
            "repetition_loops": rep_loops,
            "unused_token_hits": unused_hits,
        },
        "dev_summary_brief_500": {
            "n": n_b,
            "compliant_rate": round(sum(r["compliant"] for r in brief_results) / n_b, 4),
            "le_500c_rate": round(sum(r["le_500c"] for r in brief_results) / n_b, 4),
            "mean_stripped_chars": round(sum(r["stripped_chars"] for r in brief_results) / n_b, 1),
            "mean_headings": round(sum(r["heading_count"] for r in brief_results) / n_b, 2),
            "mean_timestamps": round(sum(r["timestamp_count"] for r in brief_results) / n_b, 2),
            "pseudo_bullets_count": sum(1 for r in brief_results if r["has_pseudo_bullets"]),
            "details": brief_results,
        },
        "dev_title": {
            "n": n_t,
            "valid_rate": round(sum(r["valid"] for r in title_results) / n_t, 4),
            "mean_format_reward": round(sum(r["format_reward"] for r in title_results) / n_t, 4),
            "bleed_rate": round(sum(1 for r in title_results if not r["zero_headings"]) / n_t, 4),
            "details": title_results,
        },
        "dev_rag_qa": {
            "n": n_r,
            "mean_score": round(sum(r["score"] for r in rag_results) / n_r, 4),
            "pass_rate": round(sum(1 for r in rag_results if r["passed"]) / n_r, 4),
            "answerable_cite_rate": round(sum(1 for r in rag_ans_rows if r["citations_found"] >= 1) / len(rag_ans_rows), 4),
            "abstention_zero_cite_rate": round(
                sum(1 for r in rag_abs_rows if r["abstained"] and r["citations_found"] == 0) / len(rag_abs_rows), 4
            ),
            "heading_bleed_rate": round(sum(1 for r in rag_results if r["has_heading_bleed"]) / n_r, 4),
            "details": rag_results,
        },
        "elapsed_s": round(time.time() - t0, 1),
    }

    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_print = {
        k: ({sk: sv for sk, sv in v.items() if sk != "details"} if isinstance(v, dict) else v)
        for k, v in report.items()
    }
    print(json.dumps(summary_print, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
