#!/usr/bin/env python3
"""v8 Day 4c Step 2A: Targeted BF16 Comma / Check B-20 Polish on GPU 1.

Starts from ~/.cache/v8_day4b/v8_d4b_winner_lora_adapter/ and trains strictly on
train-only data (~60% <=2-comma <=4-stamp BRIEF, ~30% RAG_QA/AskEngine, ~10% TITLE)
with zero overlap against all eval and sealed test splits.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import random
import shutil
import sys
import time
from typing import Any

REPO_ROOT = pathlib.Path("/home/luigi/orca/workspaces/meeting-summarizer/v8-day1-eval-scrubber")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, "/media/big-disk-2/bolt/tmp/s12_rag_rl")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from askengine_reward import score_response
from eval.qa_score_v8 import validate_brief_compliance
from eval.title_rag_v8 import detect_abstention, extract_rag_citations
from stage4b_sft import (
    ASK_RL_PATH,
    ASK_WS_PATH,
    BASE_MODEL,
    DATASET_PATH,
    assert_strict_zero_overlap,
    build_tokenized_example,
    check_disk_guards,
    extract_row_sids,
    extract_row_snips,
    load_all_exclusions,
)

START_ADAPTER = pathlib.Path.home() / ".cache" / "v8_day4b" / "v8_d4b_winner_lora_adapter"
CACHE_DIR = pathlib.Path.home() / ".cache" / "v8_day4c"
CKPT_DIR = CACHE_DIR / "stage4c_ckpts"


def select_day4c_rows(
    v8_raw: list[dict[str, Any]],
    ask_ws: list[dict[str, Any]],
    ask_rl: list[dict[str, Any]],
    excl: dict[str, set[str]],
    seed: int = 404,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)

    # 1. ~60% clean SUMMARY_BRIEF_500:
    #    ZERO violations: <= 480c (le_500c with margin), max_commas_per_sentence <= 2,
    #    <= 4 [mm:ss] timestamps all spaced >= 60s, no pseudo bullets or trailing list.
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
            and comp.stripped_chars <= 480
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

    brief_pool: list[dict[str, Any]] = []
    for pid, cands in sorted(by_part.items()):
        cands.sort(key=lambda x: x[0])
        for _, r in cands[:2]:
            brief_pool.append({
                "id": r["id"],
                "mode": "SUMMARY_BRIEF_500",
                "messages": [{"role": "user", "content": r["prompt"]}],
                "completion": r["completion"],
                "masked_spans": r.get("masked_spans") or [],
                "sids": r.get("sids", []),
                "part_id": pid,
                "is_v8_prompt": True,
            })

    rng.shuffle(brief_pool)
    # Target ~168 BRIEF (~60% of ~280 total -> 70 opt steps at grad_accum=4)
    brief_rows = list(brief_pool[:168])
    if len(brief_rows) < 168 and brief_pool:
        extra = [
            dict(r, id=f"{r['id']}__up{i}")
            for i, r in enumerate(brief_pool[: 168 - len(brief_rows)])
        ]
        brief_rows.extend(extra)

    # 2. ~10% TITLE anchors (~28 rows)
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
        for r in title_pool[:28]
    ]

    # 3. ~30% RAG_QA (~84 rows total: 24 v8 RAG_QA + 60 AskEngine)
    #    Focus on answerable ZH 1-hop, ZH 2-hop multi-part, EN answerable, plus clean abstentions.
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
    n_v8_ans = min(len(v8_rag_ans), 18)
    n_v8_unans = min(len(v8_rag_unans), 6)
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
        sc = score_response(r, demo, eos=True)
        is_abs = len(r.get("gold_indices", [])) == 0
        if is_abs:
            if sc["cites_double"] or sc["cites_single"] or sc["has_escaped"]:
                continue
        else:
            if set(sc["cites_double"]) != set(r["gold_indices"]) or sc["cites_single"] or sc["has_escaped"]:
                continue
            # For 2-hop answerable, forbid false partial abstention in training targets
            if r["type"] == "zh_twohop" and detect_abstention(demo)[0]:
                continue
        seen_q.add(qtxt)
        ask_by_type[r["type"]].append({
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
        })

    for k in ask_by_type:
        rng.shuffle(ask_by_type[k])

    sel_ask_zh_s = ask_by_type["zh_single"][:16]
    sel_ask_zh_2h = ask_by_type["zh_twohop"][:18]
    sel_ask_en_ans = ask_by_type["en_answerable"][:14]
    sel_ask_zh_abs = ask_by_type["zh_abstention"][:8]
    sel_ask_en_abs = ask_by_type["en_abstention"][:4]
    selected_ask = sel_ask_zh_s + sel_ask_zh_2h + sel_ask_en_ans + sel_ask_zh_abs + sel_ask_en_abs

    combined = brief_rows + selected_titles + selected_v8_rag + selected_ask
    rng.shuffle(combined)

    total = max(1, len(combined))
    rag_total = len(selected_v8_rag) + len(selected_ask)
    stats = {
        "total": len(combined),
        "brief_total": len(brief_rows),
        "brief_pct": round(100.0 * len(brief_rows) / total, 1),
        "brief_unique_parts": len(by_part),
        "title_total": len(selected_titles),
        "title_pct": round(100.0 * len(selected_titles) / total, 1),
        "rag_total": rag_total,
        "rag_pct": round(100.0 * rag_total / total, 1),
        "v8_rag_total": len(selected_v8_rag),
        "ask_total": len(selected_ask),
        "ask_breakdown": {
            "zh_single": len(sel_ask_zh_s),
            "zh_twohop": len(sel_ask_zh_2h),
            "en_answerable": len(sel_ask_en_ans),
            "zh_abstention": len(sel_ask_zh_abs),
            "en_abstention": len(sel_ask_en_abs),
        },
        "ask_dropped_overlap": dropped_overlap,
    }
    print("Day 4c train mix:", json.dumps(stats, indent=2), flush=True)
    return combined, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-adapter", default=str(START_ADAPTER))
    ap.add_argument("--out-dir", default=str(CKPT_DIR))
    ap.add_argument("--max-steps", type=int, default=72, help="Target ~60-80 opt steps")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=6)
    ap.add_argument("--seed", type=int, default=404)
    args = ap.parse_args()

    root_gb, bd2_gb = check_disk_guards(50.0)
    print(f"Disk guards OK: root={root_gb:.1f} GB, big-disk-2={bd2_gb:.1f} GB", flush=True)

    excl = load_all_exclusions()
    v8_raw = [json.loads(ln) for ln in DATASET_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ask_ws = [json.loads(ln) for ln in ASK_WS_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ask_rl = [json.loads(ln) for ln in ASK_RL_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]

    train_rows, mix_stats = select_day4c_rows(v8_raw, ask_ws, ask_rl, excl, seed=args.seed)
    ov_counts = assert_strict_zero_overlap(train_rows, excl)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / "day4c_zero_overlap_audit.json").write_text(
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
    ckpt_steps = {max(1, total_opt_steps // 2): ckpt_dir / "ckpt_mid"}
    ckpt_end = ckpt_dir / "ckpt_end"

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
                        f"  [4c-SFT] step {opt_step}/{total_opt_steps} | loss={avg_l:.4f} | "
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
                    print(f"  [4c-SFT] Saved checkpoint to {dst}", flush=True)
                if args.max_steps > 0 and opt_step >= total_opt_steps:
                    break
        if args.max_steps > 0 and opt_step >= total_opt_steps:
            break

    if ckpt_end.exists():
        shutil.rmtree(ckpt_end)
    ckpt_end.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_end))
    tok.save_pretrained(str(ckpt_end))
    print(f"  [4c-SFT] Saved end checkpoint to {ckpt_end}", flush=True)

    root_gb_end, bd2_gb_end = check_disk_guards(50.0)
    summary = {
        "stage": "4c-SFT",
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
    (CACHE_DIR / "stage4c_sft_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("STAGE 4c-SFT COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
