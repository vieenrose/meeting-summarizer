#!/usr/bin/env bash
# 2026-11-02 Gemma-4-26B-A4B edit-plan DPO (distill/dpo_hf.py, model split over 2 GPUs), then merge-free eval:
# LoRA served by llama-server is not possible on the MoE GGUF here, so eval runs via the HF model (next step).
set -uo pipefail
cd /home/luigi/meeting-summarizer; R=reports/g26.txt
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
CUDA_VISIBLE_DEVICES=0,1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ~/.venvs/lfm3/bin/python distill/dpo_hf.py \
  --base /media/big-disk-2/g26/bf16 --rows data/train/ep_dpo_g26.jsonl --out /media/big-disk-2/g26/dpo1 \
  --targets '.*language_model.*\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))$' \
  > logs/g26_dpo1.log 2>&1 && log "g26 dpo1 trained: $(grep 'val margin' logs/g26_dpo1.log | tail -1)" || log "g26 dpo1 FAILED"
