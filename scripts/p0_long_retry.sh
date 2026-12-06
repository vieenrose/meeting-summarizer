#!/usr/bin/env bash
# 2026-11-16 retry of the scripts/p0_long.sh steps that died at 07:04-07:05 (GPU0 out of memory: P0b d3 + 5 arms "server died").
# Waits for p0_long.sh to finish (GPU0 holds at most 3 Bolt servers + one 16 GB d3 load).
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
R=reports/p0.txt; M=/media/big-disk-2/bolt4gb/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf; G=/home/luigi/models/v5-dpo-sent3n/step1026/lora.gguf
while kill -0 $WAIT_PID 2>/dev/null; do sleep 60; done
echo "$(date +%H:%M) RETRY start" >> $R
A=""; for t in P3N PBQ; do for d in msdev q12 ali20; do for v in u r1 r2; do C=mv2eq$t-$d-$v; A="$A data/qa_s40_cal/$d runs/student/$C reports/dev_d3/$C.json"; done; done; done
CUDA_VISIBLE_DEVICES=0 ~/.venvs/d3/bin/python eval/qa_score_d3.py $A 2>&1 | grep "^d3" >> $R
echo "$(date +%H:%M) P0b retry DONE" >> $R
run() {   # TAG LORA FLOOR "DOMS"
  pgrep -f "v5_contr_watch2.sh $1\$" > /dev/null || scripts/v5_contr_watch2.sh $1 > /dev/null 2>&1 &
  if [ -n "$3" ]; then export RD_LO_FLOOR=$3; else unset RD_LO_FLOOR; fi
  LORA=$2 scripts/v5_lora_eval.sh $1 $M 32 "1 2 3 4" 8798 0 "$4"
  echo "$(date +%H:%M) $1 generated + d3 (retry)" >> $R
}
run ps3nf2L $G 2 "ivlong mslong alilong"
run ps3nL $G "" "ivlong mslong alilong"
run pbf2L "" 2 "ivlong mslong alilong"
run ps3nf2 $G 2 "q12 msdev ali20"
run pbf2 "" 2 "q12 msdev ali20"
echo "RETRY DONE $(date +%H:%M)" >> $R
