#!/usr/bin/env python3
"""v8 Day 4b Step 2: Short D2_S12 Fake-Quant QAT-KD on GPU 1.

2-phase single-GPU forward-KL distillation from merged BF16 winner to D2_S12
INT8/INT4 quantized student using QLoRA STE on 249 layers (42 INT8 + 177 INT4_other
+ 30 down4; 9 INT8 k_proj frozen), with:
  - 60% SUMMARY_BRIEF_500 / 10% TITLE / 30% RAG (v8 RAG_QA + Prime Minutes AskEngine)
  - omega_piv = 3.5 on citation, abstention, and comma-boundary tokens
  - Strictly train-only calibration + meeting-disjoint validation with 0-overlap assertion
  - Direct folding of best QLoRA checkpoint onto D2_S12 .wover.safetensors
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import math
import os
import pathlib
import random
import re
import shutil
import sys
import time
from typing import Any

REPO_ROOT = pathlib.Path("/home/luigi/orca/workspaces/meeting-summarizer/v8-day1-eval-scrubber")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, "/media/big-disk-2/bolt/tmp/s12_rag_rl")

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

from askengine_reward import score_response
from eval.qa_score_v8 import validate_brief_compliance
from eval.title_rag_v8 import detect_abstention, extract_rag_citations
from stage4b_sft import (
    ASK_RL_PATH,
    ASK_WS_PATH,
    DATASET_PATH,
    assert_strict_zero_overlap,
    check_disk_guards,
    extract_row_sids,
    extract_row_snips,
    load_all_exclusions,
)

QCFG_PATH = "/media/big-disk-2/bolt/tmp/s12_kd/qcfg_S12.json"
TARGETS_RX = r"language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$"
MAX_PROMPT_TOKS = 16384

CITE_SPAN_RE = re.compile(
    r"\[\[\d+\]\]"
    r"|\[M\d+\s*\|\s*\d{4}-\d{2}-\d{2}\s*\|\s*\d{1,2}:\d{2}(?::\d{2})?\]"
    r"|\[\d{1,2}:\d{2}(?::\d{2})?\]"
)
ABS_PHRASE_RE = re.compile(
    r"會議記錄中沒有提到|未提及|資訊不足|無法確認|矛盾|do not mention|does not mention|not mention",
    re.IGNORECASE,
)
COMMA_BOUNDARY_RE = re.compile(r"[，,。；、]")


class QLoRA(torch.nn.Module):
    on = True

    def __init__(self, q: torch.Tensor, sc: torch.Tensor, bits: int, rank: int, alpha: float, bias):
        super().__init__()
        self.register_buffer("q", q.to(torch.int8))
        self.register_buffer("sc", sc.float())
        self.lo, self.hi = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
        o, i = q.shape
        self.blk = i // sc.shape[1]
        self.scale = alpha / rank
        self.A = torch.nn.Parameter(torch.randn(rank, i) / math.sqrt(i))
        self.B = torch.nn.Parameter(torch.zeros(o, rank))
        self.bias = bias

    def full_scale(self) -> torch.Tensor:
        return self.sc.repeat_interleave(self.blk, dim=1)

    def delta_q(self) -> torch.Tensor:
        with torch.no_grad():
            return torch.round(self.scale * (self.B @ self.A) / self.full_scale())

    def weight(self, dtype: torch.dtype) -> torch.Tensor:
        sf = self.full_scale()
        w0 = self.q.float() * sf
        if not QLoRA.on:
            return w0.to(dtype)
        d = self.scale * (self.B @ self.A)
        wq = torch.clamp(self.q.float() + torch.round(d.detach() / sf), self.lo, self.hi) * sf
        return (wq + (d - d.detach())).to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight(x.dtype), self.bias)


class CpuEmb(torch.nn.Module):
    def __init__(self, e: torch.nn.Module, target_dev: torch.device):
        super().__init__()
        object.__setattr__(self, "_e", e.to("cpu"))
        self.dev = target_dev

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return object.__getattribute__(self, "_e")(ids.cpu()).to(self.dev)

    def __getattr__(self, k: str):
        try:
            return super().__getattr__(k)
        except AttributeError:
            return getattr(object.__getattribute__(self, "_e"), k)


def detach_past(past) -> None:
    if past is None:
        return
    for ly in past.layers:
        for at in ("keys", "values"):
            if getattr(ly, at, None) is not None:
                setattr(ly, at, getattr(ly, at).detach())


def run_prefix(mdl, p_ids: list[int], target_dev: torch.device, pre_chunk: int = 1024):
    past = None
    with torch.no_grad():
        for k in range(0, len(p_ids) - 1, pre_chunk):
            inp = torch.tensor([p_ids[k : min(len(p_ids) - 1, k + pre_chunk)]], device=target_dev)
            past = mdl.model(input_ids=inp, past_key_values=past, use_cache=True).past_key_values
    return past


def compute_pivot_weights(comp_text: str, offsets: list[tuple[int, int]], omega_piv: float) -> list[float]:
    piv_spans: list[tuple[int, int]] = []
    for pat in (CITE_SPAN_RE, ABS_PHRASE_RE, COMMA_BOUNDARY_RE):
        for m in pat.finditer(comp_text):
            piv_spans.append((m.start(), m.end()))
    weights: list[float] = []
    for ts, te in offsets:
        w = 1.0
        if te > ts:
            for ps, pe in piv_spans:
                if ts < pe and te > ps:
                    w = omega_piv
                    break
        weights.append(w)
    return weights


def build_calibration_dataset(
    tok: Any,
    n_train: int = 160,
    n_val: int = 12,
    omega_piv: float = 3.5,
    seed: int = 404,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build 60% Brief / 10% Title / 30% RAG (AskEngine + v8 RAG) train + meeting-disjoint val."""
    rng = random.Random(seed)
    excl = load_all_exclusions()

    v8_raw = [json.loads(ln) for ln in DATASET_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ask_ws = [json.loads(ln) for ln in ASK_WS_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ask_rl = [json.loads(ln) for ln in ASK_RL_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # 1. Clean BRIEF rows (<= 2 commas, <= 475c, <= 6 ts, compliant)
    brief_by_pid: dict[str, tuple[tuple[int, int, int], dict[str, Any]]] = {}
    for r in v8_raw:
        if r["mode"] != "SUMMARY_BRIEF_500" or (extract_row_sids(r) & excl["all_sids"]):
            continue
        c = validate_brief_compliance(r["completion"])
        if c.compliant and c.stripped_chars <= 475 and c.max_commas_per_sentence <= 2 and c.spacing_ok and not c.has_pseudo_bullets:
            pid = r.get("part_id", r["id"])
            rk = (c.max_commas_per_sentence, max(0, c.stripped_chars - 455), abs(c.stripped_chars - 405))
            if pid not in brief_by_pid or rk < brief_by_pid[pid][0]:
                brief_by_pid[pid] = (rk, r)
    brief_pool = [
        {
            "id": r["id"],
            "mode": "SUMMARY_BRIEF_500",
            "messages": [{"role": "user", "content": r["prompt"]}],
            "completion": r["completion"],
            "sids": r.get("sids", []),
            "part_id": r.get("part_id", ""),
            "is_v8_prompt": True,
        }
        for _, (_, r) in sorted(brief_by_pid.items())
    ]

    # 2. Clean TITLE rows
    title_pool = [
        {
            "id": r["id"],
            "mode": "TITLE",
            "messages": [{"role": "user", "content": r["prompt"]}],
            "completion": r["completion"],
            "sids": r.get("sids", []),
            "part_id": r.get("part_id", ""),
            "is_v8_prompt": True,
        }
        for r in v8_raw
        if r["mode"] == "TITLE" and not (extract_row_sids(r) & excl["all_sids"])
    ]

    # 3. Clean v8 RAG_QA (~70% ans / ~30% unans)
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

    # 4. Clean AskEngine (~75% ans / ~25% abs)
    seen_q: set[str] = set()
    ask_ans_pool: list[dict[str, Any]] = []
    ask_abs_pool: list[dict[str, Any]] = []
    for r in ask_ws + ask_rl:
        if (extract_row_sids(r) & excl["all_sids"]) or (r.get("id", "") in excl["all_qids"]):
            continue
        qtxt = r.get("question", "").strip()
        if not qtxt or qtxt in excl["all_qs"] or qtxt in seen_q:
            continue
        if extract_row_snips(r) & excl["all_snips"]:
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
        seen_q.add(qtxt)
        item = {
            "id": r["id"],
            "mode": "ASKENGINE_RAG",
            "ask_type": r["type"],
            "lang": r["lang"],
            "messages": [
                {"role": "system", "content": r["system"]},
                {"role": "user", "content": r["user"]},
            ],
            "completion": demo,
            "meeting_id": r.get("meeting_id", ""),
            "question": qtxt,
            "excerpts": r.get("excerpts", []),
            "is_v8_prompt": False,
        }
        if is_abs:
            ask_abs_pool.append(item)
        else:
            ask_ans_pool.append(item)

    rng.shuffle(brief_pool)
    rng.shuffle(title_pool)
    rng.shuffle(v8_rag_ans)
    rng.shuffle(v8_rag_unans)
    rng.shuffle(ask_ans_pool)
    rng.shuffle(ask_abs_pool)

    # Select meeting-disjoint validation set (n_val=12: 6 BRIEF, 2 TITLE, 2 v8_RAG, 2 AskEngine)
    val_rows: list[dict[str, Any]] = []
    val_sids: set[str] = set()

    def take_disjoint(pool: list[dict[str, Any]], k: int, avoid_sids: set[str], record_sids: set[str]) -> list[dict[str, Any]]:
        out = []
        for r in pool:
            if len(out) >= k:
                break
            rs = extract_row_sids(r)
            if rs and (rs & avoid_sids):
                continue
            out.append(r)
            record_sids.update(rs)
        return out

    v8_rag_ans_fmt = [
        {
            "id": r["id"], "mode": "RAG_QA", "messages": [{"role": "user", "content": r["prompt"]}],
            "completion": r["completion"], "sids": r.get("sids", []), "part_id": r.get("part_id", ""), "is_v8_prompt": True,
        }
        for r in v8_rag_ans
    ]
    v8_rag_unans_fmt = [
        {
            "id": r["id"], "mode": "RAG_QA", "messages": [{"role": "user", "content": r["prompt"]}],
            "completion": r["completion"], "sids": r.get("sids", []), "part_id": r.get("part_id", ""), "is_v8_prompt": True,
        }
        for r in v8_rag_unans
    ]

    val_rows.extend(take_disjoint(brief_pool, 6, val_sids, val_sids))
    val_rows.extend(take_disjoint(title_pool, 2, val_sids, val_sids))
    val_rows.extend(take_disjoint(v8_rag_ans_fmt, 1, val_sids, val_sids))
    val_rows.extend(take_disjoint(v8_rag_unans_fmt, 1, val_sids, val_sids))
    val_rows.extend(take_disjoint(ask_ans_pool, 1, val_sids, val_sids))
    val_rows.extend(take_disjoint(ask_abs_pool, 1, val_sids, val_sids))
    val_ids = {r["id"] for r in val_rows}

    def filter_train(pool: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [r for r in pool if r["id"] not in val_ids and not (extract_row_sids(r) & val_sids)]

    # 60% Brief (96), 10% Title (16), 30% RAG (48: 24 v8 RAG [17 ans / 7 abs] + 24 AskEngine [18 ans / 6 abs])
    n_brief = int(round(0.60 * n_train))
    n_title = int(round(0.10 * n_train))
    n_rag = n_train - n_brief - n_title
    n_v8_rag = n_rag // 2
    n_ask_rag = n_rag - n_v8_rag
    n_v8_ans = int(round(0.70 * n_v8_rag))
    n_v8_abs = n_v8_rag - n_v8_ans
    n_ask_ans = int(round(0.75 * n_ask_rag))
    n_ask_abs = n_ask_rag - n_ask_ans

    tr_brief = filter_train(brief_pool)[:n_brief]
    tr_title = filter_train(title_pool)[:n_title]
    tr_v8_rag = filter_train(v8_rag_ans_fmt)[:n_v8_ans] + filter_train(v8_rag_unans_fmt)[:n_v8_abs]
    tr_ask = filter_train(ask_ans_pool)[:n_ask_ans] + filter_train(ask_abs_pool)[:n_ask_abs]

    train_rows = tr_brief + tr_title + tr_v8_rag + tr_ask
    rng.shuffle(train_rows)

    ov = assert_strict_zero_overlap(train_rows + val_rows, excl)

    def tokenize_item(idx: int, r: dict[str, Any]) -> dict[str, Any]:
        p_str = tok.apply_chat_template(
            r["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
        if len(p_ids) > MAX_PROMPT_TOKS:
            hk = MAX_PROMPT_TOKS // 2
            tk = MAX_PROMPT_TOKS - hk
            p_ids = p_ids[:hk] + p_ids[-tk:]
            if r.get("is_v8_prompt"):
                assert "[任務:" in tok.decode(p_ids[-128:], skip_special_tokens=False)
        assert tok.decode(p_ids[-16:], skip_special_tokens=False).endswith("<turn|>\n<|turn>model\n")

        comp_enc = tok(r["completion"], add_special_tokens=False, return_offsets_mapping=True)
        c_ids = list(comp_enc["input_ids"])
        w_list = compute_pivot_weights(r["completion"], comp_enc["offset_mapping"], omega_piv)
        # Append <turn|> stop token (weight 1.0)
        turn_id = tok.convert_tokens_to_ids("<turn|>")
        c_ids.append(turn_id)
        w_list.append(1.0)
        return {
            "idx": idx,
            "id": r["id"],
            "mode": r["mode"],
            "p": p_ids,
            "c": c_ids,
            "w": w_list,
        }

    val_tok = [tokenize_item(i, r) for i, r in enumerate(val_rows)]
    train_tok = [tokenize_item(len(val_rows) + i, r) for i, r in enumerate(train_rows)]

    piv_frac = sum(sum(1 for w in x["w"] if w > 1.0) for x in train_tok) / max(1, sum(len(x["w"]) for x in train_tok))
    meta = {
        "n_train": len(train_tok),
        "n_val": len(val_tok),
        "train_modes": dict(collections.Counter(x["mode"] for x in train_tok)),
        "val_modes": dict(collections.Counter(x["mode"] for x in val_tok)),
        "omega_piv": omega_piv,
        "pivot_token_fraction": round(piv_frac, 4),
        "overlap_counts": ov,
    }
    print("QAT-KD calibration dataset:", json.dumps(meta, indent=2), flush=True)
    return train_tok, val_tok, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-hf", required=True)
    ap.add_argument("--base-wover", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out-wover", required=True)
    ap.add_argument("--n-train", type=int, default=160)
    ap.add_argument("--n-val", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--groups-per-step", type=int, default=4)
    ap.add_argument("--omega-piv", type=float, default=3.5)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--lr-down4", type=float, default=5e-4)
    ap.add_argument("--min-lr-down4", type=float, default=1e-4)
    ap.add_argument("--lr-int4", type=float, default=3.5e-4)
    ap.add_argument("--min-lr-int4", type=float, default=7e-5)
    ap.add_argument("--lr-int8", type=float, default=4e-5)
    ap.add_argument("--min-lr-int8", type=float, default=8e-6)
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--norm", type=float, default=500.0)
    ap.add_argument("--ans-chunk", type=int, default=128)
    ap.add_argument("--pre-chunk", type=int, default=1024)
    ap.add_argument("--topk", type=int, default=128)
    ap.add_argument("--seed", type=int, default=404)
    args = ap.parse_args()

    torch.set_num_threads(4)
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"Expected 1 visible GPU (CUDA_VISIBLE_DEVICES=1), got {torch.cuda.device_count()}")
    root_gb, bd2_gb = check_disk_guards(50.0)
    print(f"Disk guards OK: root={root_gb:.1f} GB, big-disk-2={bd2_gb:.1f} GB", flush=True)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda:0")

    out_dir = pathlib.Path(args.out_dir)
    tcache_dir = out_dir / "tcache"
    tcache_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.teacher_hf)
    train_data, val_data, cal_meta = build_calibration_dataset(
        tok, n_train=args.n_train, n_val=args.n_val, omega_piv=args.omega_piv, seed=args.seed
    )
    unique_rows = val_data + train_data

    # ================= Phase 1: Teacher BF16 Top-128 Logit Cache =================
    t_p1 = time.time()
    missing = [r for r in unique_rows if not (tcache_dir / f"{r['idx']}.pt").exists()]
    if missing:
        print(f"=== Phase 1: Caching BF16 teacher top-{args.topk} logits for {len(missing)} rows ===", flush=True)
        teacher = AutoModelForCausalLM.from_pretrained(
            args.teacher_hf, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa"
        ).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        teacher.model.language_model.embed_tokens_per_layer = CpuEmb(
            teacher.model.language_model.embed_tokens_per_layer, dev
        )
        for tname in ("audio_tower", "vision_tower", "embed_audio", "embed_vision"):
            tmod = getattr(teacher.model, tname, None)
            if tmod is not None:
                tmod.to("cpu")
        cap_t = getattr(teacher.config.get_text_config(), "final_logit_softcapping", None)
        torch.cuda.empty_cache()

        with torch.no_grad():
            for i, row in enumerate(missing, start=1):
                p_ids, c_ids = row["p"], row["c"]
                past_t = run_prefix(teacher, p_ids, dev, args.pre_chunk)
                inp = [p_ids[-1]] + c_ids[:-1]
                tlp_chunks, tid_chunks, pt_chunks = [], [], []
                for k in range(0, len(c_ids), args.ans_chunk):
                    seg = inp[k : k + args.ans_chunk]
                    ot = teacher.model(
                        input_ids=torch.tensor([seg], device=dev), past_key_values=past_t, use_cache=True
                    )
                    past_t = ot.past_key_values
                    lgt = teacher.lm_head(ot.last_hidden_state).float()[0]
                    if cap_t:
                        lgt = torch.tanh(lgt / cap_t) * cap_t
                    lpt = F.log_softmax(lgt, dim=-1)
                    tlp, tid = lpt.topk(args.topk, dim=-1)
                    ptail = (1.0 - tlp.exp().sum(-1).clamp(max=1.0 - 1e-7)).clamp(1e-7, 1.0)
                    tlp_chunks.append(tlp.to(torch.float16).cpu())
                    tid_chunks.append(tid.to(torch.int32).cpu())
                    pt_chunks.append(ptail.to(torch.float16).cpu())
                    del ot, lgt, lpt, tlp, tid, ptail
                del past_t
                dst = tcache_dir / f"{row['idx']}.pt"
                tmp_dst = tcache_dir / f"{row['idx']}.pt.tmp"
                torch.save(
                    {
                        "tlp": torch.cat(tlp_chunks, dim=0),
                        "tid": torch.cat(tid_chunks, dim=0),
                        "ptail": torch.cat(pt_chunks, dim=0),
                    },
                    tmp_dst,
                )
                os.replace(tmp_dst, dst)
                if i % 25 == 0 or i == len(missing):
                    print(
                        f"  tcache {i}/{len(missing)} in {time.time()-t_p1:.1f}s "
                        f"(VRAM={torch.cuda.max_memory_allocated()/2**30:.1f} GiB)",
                        flush=True,
                    )

        del teacher
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # ================= Phase 2: Student D2_S12 Fake-Quant QAT-KD =================
    print("=== Phase 2: Loading Student D2_S12 & installing QLoRA STE ===", flush=True)
    student = AutoModelForCausalLM.from_pretrained(
        args.teacher_hf, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa"
    )
    for p in student.parameters():
        p.requires_grad_(False)
    student.model.language_model.embed_tokens_per_layer = CpuEmb(
        student.model.language_model.embed_tokens_per_layer, dev
    )
    for tname in ("audio_tower", "vision_tower", "embed_audio", "embed_vision"):
        tmod = getattr(student.model, tname, None)
        if tmod is not None:
            tmod.to("cpu")

    WO = load_file(args.base_wover)
    QC = json.loads(pathlib.Path(QCFG_PATH).read_text())["quantization_config"]["module_quant_configs"]

    def bits_of(name: str) -> int:
        for pat, c in QC.items():
            if re.search(pat, name):
                return c["num_bits"]
        raise KeyError(name)

    # First overwrite ALL 344 quantized linear modules with exact dequantized wover weights
    # (so frozen k_proj, per_layer projections, and lm_head match the real .tflite grid)
    wo_mods = sorted(k[:-2] for k in WO.keys() if k.endswith(".q"))
    assert len(wo_mods) == 344, len(wo_mods)
    rx = re.compile(TARGETS_RX)

    n_int8 = n_int4 = n_frozen_k = n_other_q = 0
    loras: dict[str, QLoRA] = {}
    loras_int8: dict[str, QLoRA] = {}
    loras_int4_other: dict[str, QLoRA] = {}
    loras_down4: dict[str, QLoRA] = {}

    for mname in wo_mods:
        q, sc = WO[mname + ".q"], WO[mname + ".s"]
        b = 8 if sc.shape[1] == 1 else 4
        w0 = (q.float() * sc.float().repeat_interleave(q.shape[1] // sc.shape[1], dim=1)).to(torch.bfloat16)

        if mname == "lm_head":
            # Keep lm_head untied from embed_tokens so lm_head uses its exact INT8 grid
            new_lm = torch.nn.Linear(w0.shape[1], w0.shape[0], bias=False, dtype=torch.bfloat16, device=dev)
            new_lm.weight.data.copy_(w0.to(dev))
            new_lm.weight.requires_grad_(False)
            student.lm_head = new_lm
            n_other_q += 1
            continue

        mod = student.get_submodule(mname)
        assert isinstance(mod, torch.nn.Linear), (mname, type(mod))

        if rx.search(mname):
            assert b == bits_of(mname), (mname, b, bits_of(mname))
            if b == 8 and ".k_proj" in mname:
                mod.weight.data.copy_(w0.to(dev))
                n_frozen_k += 1
                continue
            par = student.get_submodule(mname.rsplit(".", 1)[0])
            attr = mname.rsplit(".", 1)[1]
            ql = QLoRA(
                q.to(dev),
                sc.to(dev),
                b,
                args.rank,
                args.alpha,
                None if mod.bias is None else mod.bias.detach().to(dev),
            ).to(dev)
            setattr(par, attr, ql)
            loras[mname] = ql
            if b == 8:
                n_int8 += 1
                loras_int8[mname] = ql
            else:
                n_int4 += 1
                if ".mlp.down_proj" in mname:
                    loras_down4[mname] = ql
                else:
                    loras_int4_other[mname] = ql
        else:
            mod.weight.data.copy_(w0.to(dev))
            n_other_q += 1

    del WO
    assert n_int8 == 42 and n_int4 == 207 and len(loras) == 249 and n_frozen_k == 9, (
        n_int8, n_int4, len(loras), n_frozen_k
    )
    assert len(loras_down4) == 30 and len(loras_int4_other) == 177

    down4_params = [p for m in loras_down4.values() for p in (m.A, m.B)]
    int4_other_params = [p for m in loras_int4_other.values() for p in (m.A, m.B)]
    int8_params = [p for m in loras_int8.values() for p in (m.A, m.B)]
    all_params = down4_params + int4_other_params + int8_params
    torch.cuda.empty_cache()
    print(
        f"Student QLoRA ready: INT8={n_int8}, INT4_other={len(loras_int4_other)}, down4={len(loras_down4)}, "
        f"frozen_k8={n_frozen_k}, other_quant={n_other_q}, trainable={sum(p.numel() for p in all_params)/1e6:.1f}M | "
        f"VRAM={torch.cuda.memory_allocated()/2**30:.1f} GiB",
        flush=True,
    )

    cap_s = getattr(student.config.get_text_config(), "final_logit_softcapping", None)

    # Verify STE B=0 identity
    probe = val_data[0]
    px = torch.tensor([probe["p"][:64] + probe["c"][:32]], device=dev)
    with torch.no_grad():
        QLoRA.on = True
        z1 = student(px).logits
        QLoRA.on = False
        z0 = student(px).logits
        QLoRA.on = True
        ste_diff = (z1 - z0).abs().max().item()
        assert ste_diff < 1e-4, ste_diff
    del px, z0, z1
    print(f"STE B=0 identity OK (max_diff={ste_diff:.2e})", flush=True)

    def run_row(row: dict[str, Any], grad_scale: float | None = None) -> tuple[float, float, float]:
        p_ids, c_ids, w_list = row["p"], row["c"], row["w"]
        tc = torch.load(tcache_dir / f"{row['idx']}.pt", map_location="cpu", weights_only=True)
        tlp_all = tc["tlp"].float().to(dev)
        tid_all = tc["tid"].long().to(dev)
        ptail_all = tc["ptail"].float().clamp(1e-7, 1.0).to(dev)
        del tc

        past_s = run_prefix(student, p_ids, dev, args.pre_chunk)
        inp = [p_ids[-1]] + c_ids[:-1]
        kl_sum = wkl_sum = w_sum = nll_sum = 0.0
        toks = len(c_ids)
        with torch.set_grad_enabled(grad_scale is not None):
            for k in range(0, toks, args.ans_chunk):
                seg = inp[k : k + args.ans_chunk]
                y_list = c_ids[k : k + args.ans_chunk]
                wc_list = w_list[k : k + args.ans_chunk]
                tlp_c = tlp_all[k : k + args.ans_chunk]
                tid_c = tid_all[k : k + args.ans_chunk]
                ptail_c = ptail_all[k : k + args.ans_chunk]

                os_out = student.model(
                    input_ids=torch.tensor([seg], device=dev), past_key_values=past_s, use_cache=True
                )
                past_s = os_out.past_key_values
                hs = os_out.last_hidden_state
                y = torch.tensor(y_list, device=dev)
                wt = torch.tensor(wc_list, dtype=torch.float32, device=dev)

                def loss_chunk(hh, yy, tl, ti, pt):
                    lgs = student.lm_head(hh).float()[0]
                    if cap_s:
                        lgs = torch.tanh(lgs / cap_s) * cap_s
                    lps = F.log_softmax(lgs, dim=-1)
                    stop = lps.gather(-1, ti)
                    kl_top = (tl.exp() * (tl - stop)).sum(-1)
                    s_top_sum = stop.exp().sum(-1).clamp(max=1.0 - 1e-7)
                    kl_tail = pt * (pt.log() - torch.log1p(-s_top_sum))
                    kl_v = (kl_top + kl_tail).clamp_min(0.0)
                    nll_v = F.nll_loss(lps.detach(), yy, reduction="none")
                    return kl_v, nll_v

                if grad_scale is not None:
                    kl_c, nll_c = checkpoint(loss_chunk, hs, y, tlp_c, tid_c, ptail_c, use_reentrant=False)
                    wkl_c = kl_c * wt
                    loss = wkl_c.sum() * grad_scale
                    loss.backward()
                    detach_past(past_s)
                    del loss
                else:
                    with torch.no_grad():
                        kl_c, nll_c = loss_chunk(hs, y, tlp_c, tid_c, ptail_c)
                        wkl_c = kl_c * wt

                kl_sum += float(kl_c.detach().sum())
                wkl_sum += float(wkl_c.detach().sum())
                w_sum += float(wt.sum())
                nll_sum += float(nll_c.detach().sum())
                del os_out, hs, y, wt, kl_c, wkl_c, nll_c, tlp_c, tid_c, ptail_c

        del past_s, tlp_all, tid_all, ptail_all
        return kl_sum / max(1, toks), wkl_sum / max(1e-6, w_sum), nll_sum / max(1, toks)

    def eval_val() -> tuple[float, float, float]:
        kls, wkls, nlls = [], [], []
        for r in val_data:
            km, wkm, nm = run_row(r, grad_scale=None)
            kls.append(km)
            wkls.append(wkm)
            nlls.append(nm)
        return sum(kls) / len(kls), sum(wkls) / len(wkls), sum(nlls) / len(nlls)

    def moved_stats() -> tuple[int, int, int]:
        m8 = sum(int((m.delta_q() != 0).sum().item()) for m in loras_int8.values())
        m4_o = sum(int((m.delta_q() != 0).sum().item()) for m in loras_int4_other.values())
        md4 = sum(int((m.delta_q() != 0).sum().item()) for m in loras_down4.values())
        return m8, m4_o + md4, md4

    def save_ckpt(path: pathlib.Path) -> None:
        sd = {f"{n}.{k}": getattr(m, k).detach().float().cpu() for n, m in loras.items() for k in ("A", "B")}
        sd["_scale"] = args.alpha / args.rank
        torch.save(sd, path)

    t0 = time.time()
    log_f = open(out_dir / "train.jsonl", "w", encoding="utf-8")
    step0_kl, step0_wkl, step0_nll = eval_val()
    best_wkl = step0_wkl
    best_kl = step0_kl
    best_step = 0
    best_moved = (0, 0, 0)
    s0 = {
        "step": 0,
        "val_kl": round(step0_kl, 5),
        "val_wkl": round(step0_wkl, 5),
        "val_nll": round(step0_nll, 5),
        "sec": round(time.time() - t0, 1),
        "vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    }
    log_f.write(json.dumps(s0) + "\n")
    log_f.flush()
    print(s0, flush=True)

    opt = torch.optim.AdamW(
        [
            {"params": down4_params, "lr": args.lr_down4, "base_lr": args.lr_down4, "min_lr": args.min_lr_down4},
            {"params": int4_other_params, "lr": args.lr_int4, "base_lr": args.lr_int4, "min_lr": args.min_lr_int4},
            {"params": int8_params, "lr": args.lr_int8, "base_lr": args.lr_int8, "min_lr": args.min_lr_int8},
        ],
        weight_decay=0.0,
    )
    steps_per_ep = math.ceil(len(train_data) / args.groups_per_step)
    total_steps = args.epochs * steps_per_ep
    step = 0
    bad_evals = 0
    stopped_early = False
    final_kl, final_wkl = step0_kl, step0_wkl

    for ep in range(args.epochs):
        if stopped_early:
            break
        ep_rows = list(train_data)
        random.Random(args.seed + 1000 + ep).shuffle(ep_rows)
        for gi in range(0, len(ep_rows), args.groups_per_step):
            for pg in opt.param_groups:
                blr, mlr = pg["base_lr"], pg["min_lr"]
                if args.warmup and step < args.warmup:
                    pg["lr"] = blr * (step + 1) / args.warmup
                else:
                    prog = (step - args.warmup) / max(1, total_steps - args.warmup)
                    pg["lr"] = mlr + 0.5 * (blr - mlr) * (1.0 + math.cos(math.pi * prog))

            bt = ep_rows[gi : gi + args.groups_per_step]
            grad_scale = 1.0 / (len(bt) * args.norm)
            kls, wkls, nlls = [], [], []
            for r in bt:
                km, wkm, nm = run_row(r, grad_scale=grad_scale)
                kls.append(km)
                wkls.append(wkm)
                nlls.append(nm)

            gn = torch.nn.utils.clip_grad_norm_(all_params, 1.0).item()
            if not math.isfinite(gn):
                raise RuntimeError(f"Non-finite grad norm at step {step+1}: {gn}")
            opt.step()
            opt.zero_grad()
            step += 1

            m8, m4, md4 = moved_stats()
            rec = {
                "step": step,
                "epoch": ep + 1,
                "kl_tok": round(sum(kls) / len(kls), 5),
                "wkl_tok": round(sum(wkls) / len(wkls), 5),
                "nll_tok": round(sum(nlls) / len(nlls), 5),
                "gnorm": round(gn, 4),
                "moved_int8": m8,
                "moved_int4": m4,
                "moved_down4": md4,
                "sec": round(time.time() - t0, 1),
            }

            if step % args.val_every == 0 or step == total_steps:
                v_kl, v_wkl, v_nll = eval_val()
                rec["val_kl"] = round(v_kl, 5)
                rec["val_wkl"] = round(v_wkl, 5)
                rec["val_nll"] = round(v_nll, 5)
                final_kl, final_wkl = v_kl, v_wkl
                if v_wkl < best_wkl:
                    best_wkl = v_wkl
                    best_kl = v_kl
                    best_step = step
                    best_moved = (m8, m4, md4)
                    save_ckpt(out_dir / "lora_best.pt")
                    rec["saved_best"] = True
                if v_wkl > step0_wkl * 1.15:
                    bad_evals += 1
                    rec["bad_evals"] = bad_evals
                else:
                    bad_evals = 0

            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            print(rec, flush=True)

            if bad_evals >= 2:
                stopped_early = True
                print(f"Divergence guard triggered at step {step}; stopping cleanly.", flush=True)
                break

    log_f.close()
    save_ckpt(out_dir / "lora_final.pt")

    # Clean up teacher logit cache immediately
    shutil.rmtree(tcache_dir, ignore_errors=True)

    # Fold best checkpoint directly onto base_wover -> out_wover
    WO_out = load_file(args.base_wover)
    ckpt_used = "base_ptq"
    moved_fold = clipped_fold = 0
    if best_step > 0 and (out_dir / "lora_best.pt").exists():
        ckpt_used = f"lora_best.pt (step={best_step})"
        L = torch.load(out_dir / "lora_best.pt", map_location="cpu", weights_only=False)
        sc_l = float(L.pop("_scale"))
        mods = sorted({k.rsplit(".", 1)[0] for k in L})
        for mname in mods:
            q = WO_out[mname + ".q"]
            s = WO_out[mname + ".s"]
            b = 8 if s.shape[1] == 1 else 4
            lo, hi = -(2 ** (b - 1)), 2 ** (b - 1) - 1
            sf = s.float().repeat_interleave(q.shape[1] // s.shape[1], dim=1)
            dq = torch.round(sc_l * (L[mname + ".B"].float() @ L[mname + ".A"].float()) / sf)
            raw = q.float() + dq
            nq = raw.clamp(lo, hi)
            clipped_fold += int((raw != nq).sum())
            moved_fold += int((nq != q.float()).sum())
            WO_out[mname + ".q"] = nq.to(torch.int8).contiguous()
    save_file(WO_out, args.out_wover)

    summary = {
        "calibration": cal_meta,
        "step0_val_kl": round(step0_kl, 6),
        "step0_val_wkl": round(step0_wkl, 6),
        "best_step": best_step,
        "best_val_kl": round(best_kl, 6),
        "best_val_wkl": round(best_wkl, 6),
        "final_val_kl": round(final_kl, 6),
        "final_val_wkl": round(final_wkl, 6),
        "best_moved_int8": best_moved[0],
        "best_moved_int4": best_moved[1],
        "best_moved_down4": best_moved[2],
        "ckpt_used": ckpt_used,
        "folded_moved_weights": moved_fold,
        "folded_clipped_weights": clipped_fold,
        "out_wover": args.out_wover,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("QAT-KD COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
