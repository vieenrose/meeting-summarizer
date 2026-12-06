#!/usr/bin/env bash
# 2026-11-04 DPO (RPO) on p500c0 on-policy pairs (k=3, Haiku judged), base = merged p500c0 BF16, prompts <= 60k chars.
cd /home/luigi/meeting-summarizer; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
~/.venvs/lfm3/bin/python distill/dpo_hf.py --base /media/big-disk-2/lfm3/merged-p500c0 --rows data/p500c0_onpol/pairs_le60k.jsonl --out /media/big-disk-2/lfm3/dpo-c0 \
  --lfm3 --targets all-linear --rank 16 --epochs 2 --lr 5e-6 --accum 8 --val-sessions 8 > logs/lfm3_c0_dpo.log 2>&1
echo "$(date +%m-%d\ %H:%M) C0 DPO DONE rc=$?" >> reports/lfm3_c0_dpo.txt
