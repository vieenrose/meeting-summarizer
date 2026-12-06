#!/usr/bin/env bash
# 2026-11-16 P0 of docs/review-2026-11-16.md, queued behind the S2 leak check on GPU0 (no training):
#  (b) mobile-v2 cut to Bolt's per-meeting length (eval/len_equal.py) -> d3 = "coverage at equal length"
#  (a) grammar without the forced minimum of sentences per topic (RD_LO_FLOOR, maximum unchanged) on psent3n and on the base
#  (c) the same at 16k parts.  q38 contradiction per arm via v5_contr_watch2.sh (GPU1 queue).
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
R=reports/p0.txt; M=/media/big-disk-2/bolt4gb/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf; G=/home/luigi/models/v5-dpo-sent3n/step1026/lora.gguf
until grep -q "CTX DONE" reports/s2/ctx.txt 2>/dev/null || ! kill -0 ${WAIT_PID:-1} 2>/dev/null; do sleep 60; done
echo "$(date +%H:%M) P0 start" >> $R
A=""; for t in P3N PBQ; do for d in msdev q12 ali20; do for v in u r1 r2; do C=mv2eq$t-$d-$v; A="$A data/qa_s40_cal/$d runs/student/$C reports/dev_d3/$C.json"; done; done; done
CUDA_VISIBLE_DEVICES=0 ~/.venvs/d3/bin/python eval/qa_score_d3.py $A >> $R 2>&1
echo "$(date +%H:%M) P0b DONE" >> $R
run() {   # TAG LORA FLOOR "NS"
  scripts/v5_contr_watch2.sh $1 > /dev/null 2>&1 &
  RD_LO_FLOOR=$3 LORA=$2 scripts/v5_lora_eval.sh $1 $M "$4" "1 2 3 4" 8798 0
  echo "$(date +%H:%M) $1 generated + d3" >> $R
}
run ps3nf2 $G 2 "32 16"
run pbf2 "" 2 "32 16"
run ps3nf4 $G 4 32
run pbf4 "" 4 32
echo "P0 DONE $(date +%H:%M)" >> $R
