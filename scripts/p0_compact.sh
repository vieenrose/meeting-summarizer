#!/usr/bin/env bash
# 2026-11-16 user: the Bolt summary of a 3-part meeting (17 topics, 2200 chars) is too long, too many topics -> compact arm, no training:
# 3..6 topics for the whole meeting shared by the parts (RD_MEET_TOPICS), budget 500 + 250 chars/h, cap 1200, part floor 300, LoRA psent3n.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
R=reports/p0_compact.txt; M=/media/big-disk-2/bolt4gb/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf; G=/home/luigi/models/v5-dpo-sent3n/step1026/lora.gguf
export RD_LO_FLOOR=2 RD_MEET_TOPICS=3,6 RD_LEN_A=500 RD_LEN_B=250 RD_PART_FLOOR=300 RD_LEN_CAP=1200
run() {   # TAG "DOMS"
  scripts/v5_contr_watch2.sh $1 > /dev/null 2>&1 &
  LORA=$G scripts/v5_lora_eval.sh $1 $M 32 "1 2 3 4" 8799 0 "$2"
  echo "$(date +%H:%M) $1 generated + d3" >> $R
}
echo "$(date +%H:%M) COMPACT start" >> $R
run ps3nc "q12 msdev ali20"; run ps3ncL "ivlong mslong alilong"
echo "COMPACT DONE $(date +%H:%M)" >> $R
