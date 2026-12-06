#!/usr/bin/env bash
# 2026-11-04 SFT on corrected-prompt teacher samples (rejection sampling, maxbad 0.20).
cd /home/luigi/meeting-summarizer; export PYTORCH_ALLOC_CONF=expandable_segments:True
# 192k not reachable on 32 GB (activations ~0.26 GiB/k tok): 98304 covers all but one 143k IVOD row.
true

true  # rows prebuilt: data/lfm3_p500c_rows.jsonl (prompt 500b samples, k<=3)
for L in 98304 65536; do
  CUDA_VISIBLE_DEVICES=0,1 ~/.venvs/lfm3/bin/torchrun --nproc_per_node 2 distill/lfm3_sft.py --rows data/lfm3_p500c_rows.jsonl \
    --out /media/big-disk-2/lfm3/lora-p500c --epochs 2 --lr 1e-4 --rank 32 --accum 16 --max-len $L --drop-long --memeff --val-sessions 8 && { echo "SFT OK max-len $L"; break; }
  echo "SFT FAILED max-len $L"
done
echo "LFM3 P500C SFT DONE"
