#!/usr/bin/env bash
# 2026-11-16 S2: full-dev eval of a1 step148, then shuffled-label control b1 (same recipe).
cd ~/meeting-summarizer; export CUDA_VISIBLE_DEVICES=0 PYTORCH_ALLOC_CONF=expandable_segments:True
python3 distill/sv_sft.py --dev data/v5/sv_dev.jsonl --adapter runs/sv/a1/step148 --eval-only --out runs/sv/a1/full148 --ans-chunk 512 --pre-chunk 1024 > logs/sv/a1_full.log 2>&1
python3 distill/sv_sft.py --rows data/v5/sv_pool.jsonl --dev data/v5/sv_dev.jsonl --dev-max 60 --out runs/sv/b1 --evals 3 --ans-chunk 512 --pre-chunk 1024 --shuffle-labels > logs/sv/b1.log 2>&1
echo "S2 NEXT DONE $(date +%H:%M)" >> logs/sv/a1_full.log
