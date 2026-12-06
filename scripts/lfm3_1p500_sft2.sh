#!/usr/bin/env bash
# 2026-11-02 retry after OOM at 64k: expandable_segments; fall back to 49152 if it OOMs again.
cd /home/luigi/meeting-summarizer; export PYTORCH_ALLOC_CONF=expandable_segments:True
for L in 65536 49152; do
  CUDA_VISIBLE_DEVICES=0,1 ~/.venvs/lfm3/bin/torchrun --nproc_per_node 2 distill/lfm3_sft.py --rows data/lfm3_1p500_rows.jsonl \
    --out /media/big-disk-2/lfm3/lora-1p500 --epochs 2 --lr 1e-4 --rank 32 --accum 16 --max-len $L --drop-long --val-sessions 8 && { echo "SFT OK max-len $L"; break; }
  echo "SFT FAILED max-len $L"
done
echo "LFM3 1P500 SFT2 DONE"
