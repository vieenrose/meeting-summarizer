#!/usr/bin/env bash
# 2026-11-16 front-loading lever without training. Bolt writes the start of each 32k part in detail and runs out of budget
# (anchors by part quintile 39/24/16/11/9 % on q12, d3 coverage 0.78 -> 0.42-0.51; mobile-v2 is flat).
# Grammar: K topics from the part's budget (RD_SPREAD_SPT sentences per topic, 3..KMAX), topic i cites only timestamps of the i-th
# time slice (RD_SPREAD), plan item i starts in that slice (RD_PLAN_SPREAD), 2..5 sentences per topic (no forced filler).
# psent3n LoRA, 32k parts, 4 seeds; own server on GPU0 (5 GB) beside p0_long.sh; q38 contradiction via v5_contr_watch2.sh.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
R=reports/p0_spread.txt; M=/media/big-disk-2/bolt4gb/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf; G=/home/luigi/models/v5-dpo-sent3n/step1026/lora.gguf
export RD_SPREAD=1 RD_PLAN_SPREAD=1 RD_LO_FLOOR=2 RD_SPREAD_HI=5
run() {   # TAG SPT KMAX "DOMS"
  scripts/v5_contr_watch2.sh $1 > /dev/null 2>&1 &
  RD_SPREAD_SPT=$2 RD_SPREAD_KMAX=$3 LORA=$G scripts/v5_lora_eval.sh $1 $M 32 "1 2 3 4" 8799 0 "$4"
  echo "$(date +%H:%M) $1 generated + d3" >> $R
}
echo "$(date +%H:%M) SPREAD start" >> $R
run ps3nsp 4 6 "q12 msdev ali20"
run ps3nspL 4 6 "ivlong mslong alilong"
run ps3nsp3 3 8 "q12 msdev ali20"
run ps3nsp3L 3 8 "ivlong mslong alilong"
echo "SPREAD DONE $(date +%H:%M)" >> $R
