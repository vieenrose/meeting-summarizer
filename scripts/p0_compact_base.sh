#!/usr/bin/env bash
# 2026-11-16 user: compact is preferred to long. Same-batch control of scripts/p0_compact.sh: Bolt base (no LoRA) in the compact format,
# so the gain of the sentence DPO (psent3n) is measured in the format that ships. Tags pbc (std sets) / pbcL (long sets).
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
R=reports/p0_compact.txt; M=/media/big-disk-2/bolt4gb/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf
export RD_LO_FLOOR=2 RD_MEET_TOPICS=3,6 RD_LEN_A=500 RD_LEN_B=250 RD_PART_FLOOR=300 RD_LEN_CAP=1200
run() {   # TAG "DOMS"
  scripts/v5_contr_watch2.sh $1 > /dev/null 2>&1 &
  LORA="" scripts/v5_lora_eval.sh $1 $M 32 "1 2 3 4" 8798 0 "$2"
  echo "$(date +%H:%M) $1 generated + d3" >> $R
}
echo "$(date +%H:%M) COMPACT BASE start" >> $R
run pbc "q12 msdev ali20"; run pbcL "ivlong mslong alilong"
echo "COMPACT BASE DONE $(date +%H:%M)" >> $R
