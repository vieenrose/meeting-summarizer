#!/usr/bin/env bash
# 2026-11-16 P0e front-loading, compact format: plan = time ranges fixed by code (K = topics of the part), each topic title starts
# with its range (stripped after generation), anchors free. Smoke (6 parts): anchors by part quintile 54/2/13/22/9 vs 72/14/12/2/0,
# 85 % of anchors inside their range, unsupported 6 % (the forced-anchor arm `st` gave 42 %).
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
M=/media/big-disk-2/bolt4gb/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf; G=/home/luigi/models/v5-dpo-sent3n/step1026/lora.gguf; R=reports/p0_headrange.txt
export RD_LO_FLOOR=2 RD_MEET_TOPICS=3,6 RD_LEN_A=500 RD_LEN_B=250 RD_PART_FLOOR=300 RD_LEN_CAP=1200
export RD_PLAN_RANGE=1 RD_HEAD_RANGE=1 RD_SPREAD_TOPICS=1
echo "$(date +%H:%M) HEADRANGE start" >> $R
run() { scripts/v5_contr_watch2.sh $1 > /dev/null 2>&1 &
        LORA=$G scripts/v5_lora_eval.sh $1 $M 32 "1 2 3 4" 8796 0 "$2"; echo "$(date +%H:%M) $1 generated + d3" >> $R; }
run ps3nphL "ivlong mslong alilong"
run ps3nph "q12 msdev ali20"
echo "HEADRANGE DONE $(date +%H:%M)" >> $R
