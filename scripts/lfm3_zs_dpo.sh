#!/usr/bin/env bash
# DPO (RPO) on zero-shot on-policy pairs, LFM3-1.7B BF16 base, prompts <= 60k chars.
cd /home/luigi/meeting-summarizer; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
~/.venvs/lfm3/bin/python distill/dpo_hf.py --base /media/big-disk-2/lfm3/LFM3-1.7B --rows data/zs_onpol/pairs_le60k.jsonl --out /media/big-disk-2/lfm3/dpo-zs1 \
  --lfm3 --targets all-linear --rank 16 --epochs 2 --lr 5e-6 --accum 8 --val-sessions 6 > logs/lfm3_zs_dpo.log 2>&1
echo "$(date +%m-%d\ %H:%M) ZS DPO DONE rc=$?" >> reports/lfm3_zs_dpo.txt
