#!/usr/bin/env python3
"""Merge winning v8 LoRA adapter into BF16 base, assert 0 NaN/Inf, and quantize to D2_S12 .wover.safetensors."""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil
import sys
import time
from typing import Any

import numpy as np
import torch
from peft import PeftModel
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "/media/big-disk-2/bolt/bf16"
REF_WOVER = "/media/big-disk-2/bolt/tmp/s12_rag_rl/D2_S12_g1f1sp_ragrl_ws.wover.safetensors"
REF_KEEP_IDS = "/media/big-disk-2/bolt/tmp/s12_rag_rl/keep_v6_rag_en_31735.txt"
INT4_FLOOR = np.float32(2.0 ** -14)


def check_disk_guard(min_free_gb: float = 50.0) -> float:
    free_gb = shutil.disk_usage("/media/big-disk-2").free / (1024 ** 3)
    if free_gb < min_free_gb:
        raise RuntimeError(f"Disk guard triggered: {free_gb:.1f} GB free < {min_free_gb} GB")
    return free_gb


def build_v8_keep_ids(tok: Any, out_path: pathlib.Path) -> list[int]:
    """Start from keep_v6_rag_en_31735.txt (K=31,735, 0 <unused*>) and ensure 100% v8 prompt/output coverage."""
    kept = [int(x.strip()) for x in pathlib.Path(REF_KEEP_IDS).read_text().splitlines() if x.strip()]
    assert len(kept) == 31735, len(kept)
    id_to_tok = {v: k for k, v in tok.get_vocab().items()}
    assert all(not re.match(r"^<unused\d+>$", id_to_tok.get(tid, "")) for tid in kept)

    # Check any missing v8 structural/completion tokens
    required_strings = [
        "[系統模式: 會議資訊處理｜非對話模式｜禁止開場白、客套與思考過程]\n",
        "\n[任務: 全場會議標題 — 僅輸出一行不超過20字純文字標題，不含時間碼或#號]",
        "\n[任務: 精簡執行簡報500字]",
        "\n[問題]\n測試\n[任務: 跨會議問答 — 僅依據上方會議片段回答，每項陳述附上來源引用 "
        "[M編號 | YYYY-MM-DD | mm:ss]，緊接在該會議陳述之後；"
        "只引用直接回答問題所指實體的會議；"
        "若片段未提及、資訊不足、無法確認或內容矛盾，請明確標示「未提及」、「資訊不足」、「無法確認」或「矛盾」；"
        "若已引用任一會議，則對已引用的會議不得使用上述標示，僅當某個子問題確實缺漏時才以一句話說明缺漏部分；"
        "切勿推測或引用無關來源，禁止輸出 ## 標題]",
        "[M1 | 2026-08-15 | 12:34]",
        "Office",
    ]
    kept_set = set(kept)
    need_ids: list[int] = []
    for s in required_strings:
        for tid in tok(s, add_special_tokens=False)["input_ids"]:
            if tid not in kept_set and tid not in need_ids:
                need_ids.append(tid)

    if need_ids:
        # Replace lowest-priority ASCII-only filler tokens at the end of kept (preserving all core/structural tokens)
        ascii_re = re.compile(r"^[\u2581\x20-\x7e]+$")
        replaceable = [tid for tid in reversed(kept) if ascii_re.match(id_to_tok.get(tid, "")) and len(id_to_tok.get(tid, "")) >= 5]
        assert len(replaceable) >= len(need_ids), f"Not enough replaceable slots: {len(replaceable)} < {len(need_ids)}"
        drop_set = set(replaceable[: len(need_ids)])
        kept = sorted((kept_set - drop_set) | set(need_ids))
        print(f"Replaced {len(need_ids)} filler ASCII tokens with v8 tokens: {[(tid, id_to_tok.get(tid)) for tid in need_ids]}")

    assert len(kept) == 31735
    assert all(not re.match(r"^<unused\d+>$", id_to_tok.get(tid, "")) for tid in kept)
    out_path.write_text("\n".join(str(tid) for tid in kept) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} (K={len(kept)}, 0 <unused*>, 100% v8 coverage)")
    return kept


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--merged-dir", required=True)
    ap.add_argument("--out-wover", required=True)
    ap.add_argument("--out-keep-ids", required=True)
    args = ap.parse_args()

    t0 = time.time()
    free_gb = check_disk_guard(50.0)
    print(f"Disk guard OK: {free_gb:.1f} GB free")

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    build_v8_keep_ids(tok, pathlib.Path(args.out_keep_ids))

    print(f"Loading base BF16 model + adapter {args.adapter} on CPU...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, device_map="cpu")
    model = PeftModel.from_pretrained(base, args.adapter)
    merged = model.merge_and_unload()

    # Assert 0 NaN / Inf tensors
    nan_inf = []
    sd = merged.state_dict()
    for k, v in sd.items():
        if torch.is_floating_point(v):
            if torch.isnan(v).any() or torch.isinf(v).any():
                nan_inf.append(k)
    assert not nan_inf, f"Found NaN/Inf tensors after merge: {nan_inf[:10]}"
    print(f"Verified 0 NaN/Inf across {len(sd)} merged tensors.", flush=True)

    merged_dir = pathlib.Path(args.merged_dir)
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tok.save_pretrained(str(merged_dir))
    print(f"Saved merged_bf16 to {merged_dir} in {time.time()-t0:.1f}s", flush=True)

    # Quantize to D2_S12 .wover.safetensors matching REF_WOVER exact module names & bitwidths
    ref = safe_open(REF_WOVER, "np")
    mods = sorted(k[:-2] for k in ref.keys() if k.endswith(".q"))
    assert len(mods) == 344, len(mods)

    out_tensors: dict[str, torch.Tensor] = {}
    pc_cnt = bw_cnt = 0
    for m in mods:
        ref_q = ref.get_tensor(m + ".q")
        ref_s = ref.get_tensor(m + ".s")
        w_key = f"{m}.weight"
        if w_key not in sd and m == "lm_head":
            w_key = "model.language_model.embed_tokens.weight"
        assert w_key in sd, f"Missing {w_key} in merged state_dict"
        w = sd[w_key].float().numpy()
        assert w.shape == ref_q.shape, (m, w.shape, ref_q.shape)

        if ref_s.shape[1] == 1:
            # Per-channel INT8 [-128, 127]
            s = np.maximum(np.max(np.abs(w), axis=1, keepdims=True) / 127.0, 1e-12).astype(np.float32)
            q = np.clip(np.round(w / s), -128, 127).astype(np.int8)
            pc_cnt += 1
        else:
            # Blockwise INT4 [-8, 7], blk = 32, scale floored at 2^-14
            blk = w.shape[1] // ref_s.shape[1]
            assert blk == 32 and w.shape[1] % blk == 0, (m, w.shape, ref_s.shape)
            w_blk = w.reshape(w.shape[0], ref_s.shape[1], blk)
            s = np.maximum(np.max(np.abs(w_blk), axis=2) / 7.0, INT4_FLOOR).astype(np.float32)
            # Match float16 scale precision used in tflite flatbuffer
            s_f16 = s.astype(np.float16).astype(np.float32)
            q = np.clip(np.round(w_blk / s_f16[:, :, None]), -8, 7).reshape(w.shape).astype(np.int8)
            s = s_f16
            bw_cnt += 1

        out_tensors[m + ".q"] = torch.from_numpy(q).contiguous()
        out_tensors[m + ".s"] = torch.from_numpy(s).contiguous()

    save_file(out_tensors, args.out_wover)
    print(
        f"Wrote {args.out_wover}: {len(out_tensors)} tensors "
        f"(pc_int8={pc_cnt}, bw_int4={bw_cnt}) in {time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
