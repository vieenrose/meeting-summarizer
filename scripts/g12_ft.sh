#!/usr/bin/env bash
# 2026-11-02 Gemma-4-12B (dense): edit-plan DPO pairs from its own samples, then BF16 LoRA DPO (attn+MLP) on 2 GPUs (no Unsloth).
set -uo pipefail
cd /home/luigi/meeting-summarizer; R=reports/g26.txt
while kill -0 3380463 2>/dev/null; do sleep 30; done      # c1 compression eval holds the GPUs
bash scripts/g12_dpo_pairs.sh || exit 1
CUDA_VISIBLE_DEVICES=0,1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ~/.venvs/lfm3/bin/python distill/dpo_hf.py \
  --base /media/big-disk-2/g12/bf16 --rows data/train/ep_dpo_g12.jsonl --out /media/big-disk-2/g12/dpo1 \
  --targets '.*language_model.*\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))$' \
  > logs/g12_dpo1.log 2>&1; rc=$?
echo "$(date +%m-%d\ %H:%M) g12 DPO exit $rc | $(grep 'val margin' logs/g12_dpo1.log | head -1) -> $(grep 'val margin' logs/g12_dpo1.log | tail -1)" >> $R
