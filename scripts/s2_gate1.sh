#!/usr/bin/env bash
# 2026-11-16 S2 gate 1: Bolt zero-shot self-verification AUC vs q38 labels (pool32 seed 1), Bolt server on GPU0 port 8798.
cd ~/meeting-summarizer; R=reports/s2/gate1.txt
for d in alimeeting moneyshow ivod; do
  python3 eval/self_verify.py reports/v5_contr/pool32-$d-s1.json data/v5/n32k/$d/transcripts reports/s2/sv-$d-s1.jsonl --parallel 4 --max-parts 50 >> $R 2>&1
done; echo "GATE1 DONE $(date +%H:%M)" >> $R
