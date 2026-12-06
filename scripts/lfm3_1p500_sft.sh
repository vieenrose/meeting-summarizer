#!/usr/bin/env bash
# 2026-11-02 LFM3-1.7B LoRA SFT one-pass ~500-token list (teacher Gemma-4-31B), 64k cap, longer rows dropped, 2 GPU DP.
cd /home/luigi/meeting-summarizer
until grep -q "G31 500 GEN DONE" logs/g31_onepass500.log; do sleep 60; done
SV=$(ps -eo pid,args | awk '/llama-server/ && /--port 8635/ && !/awk/ {print $1}'); [ -n "$SV" ] && kill $SV; sleep 20
python3 distill/build_onepass_rows.py data/lfm3_1p500_rows.jsonl
CUDA_VISIBLE_DEVICES=0,1 ~/.venvs/lfm3/bin/torchrun --nproc_per_node 2 distill/lfm3_sft.py --rows data/lfm3_1p500_rows.jsonl \
  --out /media/big-disk-2/lfm3/lora-1p500 --epochs 2 --lr 1e-4 --rank 32 --accum 16 --max-len 65536 --drop-long --val-sessions 8
echo "LFM3 1P500 SFT DONE"
