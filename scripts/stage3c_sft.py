#!/usr/bin/env python3
"""v8 Day 3c Stage 3c-SFT: Length + RAG Micro-Polish on GPU 1 starting from Day 3b LoRA adapter."""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import shutil
import sys
import time
from collections import defaultdict
from typing import Any

REPO_ROOT = pathlib.Path("/home/luigi/orca/workspaces/meeting-summarizer/v8-day1-eval-scrubber")
sys.path.insert(0, str(REPO_ROOT))

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval.qa_score_v8 import validate_brief_compliance
from eval.title_rag_v8 import extract_rag_citations, detect_abstention

BASE_MODEL = "/media/big-disk-2/bolt/bf16"
DAY2_DIR = pathlib.Path("/media/big-disk-2/bolt/tmp/v8_day2")
DAY1_DIR = DAY2_DIR / "day1_teacher"
DAY3B_ADAPTER = pathlib.Path("/media/big-disk-2/bolt/tmp/v8_day3b/v8_day3b_lora_adapter")
DATASET_PATH = DAY2_DIR / "v8_day2_sft_dataset.jsonl"
DATA_DIR = pathlib.Path("/home/luigi/meeting-summarizer/data")
V5_N32K_DIR = DATA_DIR / "v5/n32k"

CACHE_DIR = pathlib.Path.home() / ".cache" / "v8_day4"
CKPT_DIR = CACHE_DIR / "stage3c_ckpts"
CKPT_MID = CKPT_DIR / "ckpt_mid"
CKPT_END = CKPT_DIR / "ckpt_end"

MAX_SEQ_LEN = 20480


def check_disk_guard(min_free_gb: float = 50.0) -> float:
    usage = shutil.disk_usage("/media/big-disk-2")
    free_gb = usage.free / (1024 ** 3)
    if free_gb < min_free_gb:
        raise RuntimeError(f"Disk guard triggered: {free_gb:.1f} GB free < {min_free_gb} GB")
    return free_gb


def load_exclusions() -> tuple[set[str], set[str], set[str]]:
    manifest = json.loads((DAY1_DIR / "manifest_track_b_v2_scrubbed_sha256.json").read_text())
    v8_sids = set(manifest["split"]["v8test_sids"])

    v6_sids: set[str] = set()
    m6 = json.loads((DATA_DIR / "ivod_v6test_manifest.json").read_text())
    for s in m6.get("sessions", []):
        if isinstance(s, dict) and "ivod_id" in s:
            v6_sids.add(f"ivod_{s['ivod_id']}")

    v5_and_other_excl: set[str] = set()
    for name in (
        "split_v2.json",
        "split.json",
        "split_a4test.json",
        "split_ali20.json",
        "split_msdev.json",
        "split_rt_heldout38.json",
        "split_rt_dev.json",
    ):
        p = DATA_DIR / name
        if p.exists():
            obj = json.loads(p.read_text())
            for k in ("heldout", "test", "val", "dev"):
                if k in obj and isinstance(obj[k], list):
                    for item in obj[k]:
                        sid = item if isinstance(item, str) else item.get("session") or item.get("id") or ""
                        if sid:
                            v5_and_other_excl.add(sid)

    for sub in ("tali", "ta4", "tivod", "tms", "ali20", "msdev", "msdev3", "q12"):
        sub_dir = V5_N32K_DIR / sub
        if sub_dir.exists():
            for p in sub_dir.rglob("*.txt"):
                v5_and_other_excl.add(p.stem.split("__p")[0])

    return v8_sids, v6_sids, v5_and_other_excl


def assert_zero_overlap(rows: list[dict[str, Any]]) -> None:
    v8_sids, v6_sids, v5_excl = load_exclusions()
    all_sids: set[str] = set()
    for r in rows:
        for s in r.get("sids", []):
            all_sids.add(s)
        pid = r.get("part_id", "")
        if pid:
            all_sids.add(pid.split("__p")[0])
    v8_ov = len(all_sids & v8_sids)
    v6_ov = len(all_sids & v6_sids)
    v5_ov = len(all_sids & v5_excl)
    assert v8_ov == 0 and v6_ov == 0 and v5_ov == 0, (
        f"Split overlap detected: v8test_ov={v8_ov}, v6test_ov={v6_ov}, v5test_ov={v5_ov}"
    )
    print(f"Split isolation OK: v8test_ov={v8_ov}, v6test_ov={v6_ov}, v5test_ov={v5_ov}")


def build_tokenized_example(row: dict[str, Any], tok: Any) -> dict[str, Any]:
    prompt_str = tok.apply_chat_template(
        [{"role": "user", "content": row["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    full_str = tok.apply_chat_template(
        [
            {"role": "user", "content": row["prompt"]},
            {"role": "assistant", "content": row["completion"]},
        ],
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

    # Assert 100% of formatted training sequences preserve [任務: and <turn|>\n<|turn>model\n
    tail_128 = tok.decode(kept_prompt_ids[-128:], skip_special_tokens=False)
    tail_16 = tok.decode(kept_prompt_ids[-16:], skip_special_tokens=False)
    assert "[任務:" in tail_128, f"Missing '[任務:' in prompt tail for {row['id']}: {tail_128!r}"
    assert tail_16.endswith("<turn|>\n<|turn>model\n"), (
        f"Missing '<turn|>\\n<|turn>model\\n' in prompt tail for {row['id']}: {tail_16!r}"
    )
    assert len(input_ids) <= MAX_SEQ_LEN, f"Len {len(input_ids)} > {MAX_SEQ_LEN}"

    return {
        "id": row["id"],
        "mode": row["mode"],
        "input_ids": input_ids,
        "labels": labels,
        "masked_tok_count": masked_tok_count,
        "was_truncated": was_truncated,
    }


def select_stage3c_rows(raw_rows: list[dict[str, Any]], seed: int = 333) -> list[dict[str, Any]]:
    rng = random.Random(seed)

    # 1. Compliant SUMMARY_BRIEF_500 <= 465 stripped chars, deduplicated per part_id
    by_part: dict[str, tuple[int, dict[str, Any]]] = {}
    for r in raw_rows:
        if r["mode"] != "SUMMARY_BRIEF_500":
            continue
        comp = validate_brief_compliance(r["completion"])
        if (
            comp.compliant
            and comp.stripped_chars <= 465
            and 2 <= comp.heading_count <= 3
            and comp.timestamp_count >= 3
            and comp.spacing_ok
            and not comp.has_pseudo_bullets
        ):
            pid = r.get("part_id", r["id"])
            # Prefer concise 340-460c completions
            if pid not in by_part or abs(comp.stripped_chars - 420) < abs(by_part[pid][0] - 420):
                by_part[pid] = (comp.stripped_chars, r)

    brief_rows: list[dict[str, Any]] = []
    ivod_upweighted = 0
    long_upweighted = 0
    for pid, (chars, r) in sorted(by_part.items()):
        brief_rows.append(r)
        # Upweight (3x) dense/long IVOD legislative parts in 340-460c
        if "ivod" in pid and 340 <= chars <= 460:
            brief_rows.extend([r, r])
            ivod_upweighted += 1
        # Upweight (2x) other long dense parts (>24k chars) in 340-460c
        elif len(r["prompt"]) > 24000 and 340 <= chars <= 460:
            brief_rows.append(r)
            long_upweighted += 1

    # 2. Balanced verified RAG_QA rows: equal answerable (with [ID] citations) + genuine zero-cite abstentions
    rag_ans = [
        r for r in raw_rows
        if r["mode"] == "RAG_QA"
        and r.get("answerable") is True
        and len(extract_rag_citations(r["completion"])) >= 1
    ]
    rag_unans = [
        r for r in raw_rows
        if r["mode"] == "RAG_QA"
        and r.get("answerable") is False
        and len(extract_rag_citations(r["completion"])) == 0
        and detect_abstention(r["completion"])[0]
    ]
    rng.shuffle(rag_ans)
    rng.shuffle(rag_unans)
    # Prioritize carbon_rag_20 rows in answerable if available
    carbon_ans = [r for r in rag_ans if "carbon" in r.get("source", "")]
    other_ans = [r for r in rag_ans if "carbon" not in r.get("source", "")]
    n_rag_each = min(len(rag_ans), len(rag_unans), 58)
    selected_rag = (carbon_ans + other_ans)[:n_rag_each] + rag_unans[:n_rag_each]

    # 3. TITLE replay (~36 rows)
    title_rows = [r for r in raw_rows if r["mode"] == "TITLE"]
    rng.shuffle(title_rows)
    selected_titles = title_rows[:36]

    combined = brief_rows + selected_rag + selected_titles
    rng.shuffle(combined)
    print(
        f"Stage 3c rows (seed={seed}): total={len(combined)} | "
        f"BRIEF={len(brief_rows)} (unique={len(by_part)}, ivod_3x={ivod_upweighted}, long_2x={long_upweighted}) | "
        f"RAG_QA={len(selected_rag)} ({n_rag_each} ans + {n_rag_each} unans) | "
        f"TITLE={len(selected_titles)}"
    )
    return combined


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-steps", type=int, default=0, help="If >0, run only N opt steps for sanity test")
    args = parser.parse_args()

    torch.set_num_threads(4)
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"Expected 1 visible GPU (GPU 1), got {torch.cuda.device_count()}")
    free_gb = check_disk_guard(50.0)
    print(f"Disk guard OK: {free_gb:.1f} GB free")
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    raw_rows = [json.loads(ln) for ln in DATASET_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert_zero_overlap(raw_rows)

    train_rows = select_stage3c_rows(raw_rows, seed=333)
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
    print(f"Tokenized {len(exs)} examples (max={max_len}, trunc={trunc_cnt}) in {time.time()-t0:.1f}s")

    grad_accum = 4
    total_opt_steps = math.ceil(len(exs) / grad_accum)
    if args.test_steps > 0:
        exs = exs[: args.test_steps * grad_accum]
        total_opt_steps = args.test_steps

    mid_step = total_opt_steps // 2
    warmup_steps = 4
    lr = 3e-5
    min_lr_ratio = 0.1
    print(
        f"Stage 3c-SFT: items={len(exs)}, grad_accum={grad_accum}, opt_steps={total_opt_steps}, "
        f"mid_ckpt_step={mid_step}, lr={lr}, min_lr={lr*min_lr_ratio}"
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
    model = PeftModel.from_pretrained(model, str(DAY3B_ADAPTER), is_trainable=True)
    model.to("cuda")
    model.print_trainable_parameters()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    model.train()
    optimizer.zero_grad(set_to_none=True)

    opt_step = 0
    running_loss = 0.0
    accum_count = 0
    step_losses: list[float] = []
    mode_losses: dict[str, list[float]] = defaultdict(list)
    t_train = time.time()

    for idx, ex in enumerate(exs, start=1):
        input_ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device="cuda")
        labels = torch.tensor([ex["labels"]], dtype=torch.long, device="cuda")
        positions = (labels[0, 1:] != -100).nonzero().squeeze(-1)

        if positions.numel() > 0:
            out = model(input_ids=input_ids, logits_to_keep=positions, use_cache=False)
            logits = out.logits[0].float()
            loss = torch.nn.functional.cross_entropy(logits, labels[0, positions + 1], reduction="mean")
            assert not torch.isnan(loss) and not torch.isinf(loss), f"NaN/Inf loss on {ex['id']}"
            (loss / grad_accum).backward()
            l_val = float(loss.item())
            running_loss += l_val
            accum_count += 1
            mode_losses[ex["mode"]].append(l_val)
            del out, logits, loss
            if len(ex["input_ids"]) > 16384:
                torch.cuda.empty_cache()

        if idx % grad_accum == 0 or idx == len(exs):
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
            print(
                f"  [3c-SFT] step {opt_step}/{total_opt_steps} | loss={avg_l:.4f} | "
                f"lr={cur_lr:.2e} | peak_vram={peak_mb:.0f} MB | elapsed={time.time()-t_train:.1f}s",
                flush=True,
            )

            if args.test_steps == 0 and opt_step == mid_step:
                if CKPT_MID.exists():
                    shutil.rmtree(CKPT_MID)
                CKPT_MID.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(CKPT_MID))
                tok.save_pretrained(str(CKPT_MID))
                print(f"  [3c-SFT] Saved mid-epoch checkpoint to {CKPT_MID}", flush=True)

    if args.test_steps > 0:
        print(f"Sanity test PASS! peak_vram={torch.cuda.max_memory_allocated() / (1024 ** 3):.2f} GB")
        return

    if CKPT_END.exists():
        shutil.rmtree(CKPT_END)
    CKPT_END.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(CKPT_END))
    tok.save_pretrained(str(CKPT_END))
    print(f"  [3c-SFT] Saved end-of-epoch checkpoint to {CKPT_END}", flush=True)

    free_gb_end = check_disk_guard(50.0)
    summary = {
        "stage": "3c-SFT",
        "lr": lr,
        "min_lr": lr * min_lr_ratio,
        "opt_steps": opt_step,
        "initial_loss": round(step_losses[0], 4) if step_losses else None,
        "final_loss": round(step_losses[-1], 4) if step_losses else None,
        "mode_mean_losses": {m: round(sum(v) / len(v), 4) for m, v in mode_losses.items() if v},
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        "elapsed_s": round(time.time() - t_train, 1),
        "disk_free_gb": round(free_gb_end, 2),
        "ckpt_mid": str(CKPT_MID),
        "ckpt_end": str(CKPT_END),
    }
    (CACHE_DIR / "stage3c_sft_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("STAGE 3c-SFT COMPLETE:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
