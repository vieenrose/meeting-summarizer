#!/usr/bin/env bash
# 2026-11-16 P0c/P0e in the compact format: front-loading lever that adds no topic = smaller parts (16k), topics of the meeting
# still shared by the parts (RD_MEET_TOPICS=3,6), same meeting budget (cap 1200), part floor 200 (6 parts x 200 = the cap).
# Anchor-slice constraints were rejected on a smoke test (the model keeps its content and takes a wrong anchor of the slice).
# ps3nc16 = default plan line (3..6 items); ps3nc16pt = as many plan items as topics (RD_PLAN_TOPICS). Compare with ps3nc / ps3ncL (32k).
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
R=reports/p0_compact16.txt; M=/media/big-disk-2/bolt4gb/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf; G=/home/luigi/models/v5-dpo-sent3n/step1026/lora.gguf
export RD_LO_FLOOR=2 RD_MEET_TOPICS=3,6 RD_LEN_A=500 RD_LEN_B=250 RD_PART_FLOOR=200 RD_LEN_CAP=1200
run() {   # TAG "DOMS"
  scripts/v5_contr_watch2.sh $1 > /dev/null 2>&1 &
  LORA=$G scripts/v5_lora_eval.sh $1 $M 16 "1 2 3 4" 8799 0 "$2"
  echo "$(date +%H:%M) $1 generated + d3" >> $R
}
echo "$(date +%H:%M) COMPACT16 start" >> $R
run ps3nc16L "ivlong mslong alilong"; RD_PLAN_TOPICS=1 run ps3nc16ptL "ivlong mslong alilong"; run ps3nc16 "q12 msdev ali20"
echo "COMPACT16 DONE $(date +%H:%M)" >> $R
