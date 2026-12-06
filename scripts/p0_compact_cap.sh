#!/usr/bin/env bash
# 2026-11-16 long sets: compact coverage 0.20/0.12/0.31 at cap 1200 -> is the cap too tight for 4-6 h? Same compact format, cap 2000.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
R=reports/p0_compact.txt; M=/media/big-disk-2/bolt4gb/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf; G=/home/luigi/models/v5-dpo-sent3n/step1026/lora.gguf
export RD_LO_FLOOR=2 RD_MEET_TOPICS=3,6 RD_LEN_A=500 RD_LEN_B=250 RD_PART_FLOOR=300 RD_LEN_CAP=2000
scripts/v5_contr_watch2.sh ps3nc20L > /dev/null 2>&1 &
LORA=$G scripts/v5_lora_eval.sh ps3nc20L $M 32 "1 2" 8799 0 "ivlong mslong alilong"
for d in ivlong mslong alilong; do for s in 1 2; do
  CUDA_VISIBLE_DEVICES=0 ~/.venvs/d3/bin/python eval/qa_score_d3.py data/v5long/qa_$d runs/student/ps3nc20L-n32k-$d-s$s reports/d3set-ps3nc20L-$d-s$s.json 2>&1 | grep "^d3" >> $R
done; done
echo "CAP20 DONE $(date +%H:%M)" >> $R
