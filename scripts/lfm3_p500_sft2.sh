#!/usr/bin/env bash
# 2026-11-03 SFT round 2: all meetings incl. >64k-token transcripts (user: never exclude long meetings) + AISHELL-4.
cd /home/luigi/meeting-summarizer; export PYTORCH_ALLOC_CONF=expandable_segments:True
# 192k not reachable on 32 GB (activations ~0.26 GiB/k tok): 98304 covers all but one 143k IVOD row.
true

python3 distill/build_onepass_rows_p500.py data/lfm3_p500b_rows.jsonl --ctx 98304 --exclude data/split_lfm3_select.json --maxbad 0.20
for L in 98304 65536; do
  CUDA_VISIBLE_DEVICES=0,1 ~/.venvs/lfm3/bin/torchrun --nproc_per_node 2 distill/lfm3_sft.py --rows data/lfm3_p500b_rows.jsonl \
    --out /media/big-disk-2/lfm3/lora-p500b --epochs 2 --lr 1e-4 --rank 32 --accum 16 --max-len $L --drop-long --memeff --val-sessions 8 && { echo "SFT OK max-len $L"; break; }
  echo "SFT FAILED max-len $L"
done
echo "LFM3 P500B SFT DONE"
