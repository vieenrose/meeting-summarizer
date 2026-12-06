#!/usr/bin/env bash
# 2026-11-16 P0 of docs/review-2026-11-16.md, replaces scripts/p0_format.sh (user: evaluate on transcripts that need > 2 windows of 32k).
# Queued behind the S2 leak check on GPU0, no training. Order:
#  (b) mobile-v2 cut to Bolt's per-meeting length (eval/len_equal.py) -> d3 = "coverage at equal length" on the standard sets
#  long sets (data/v5long, 15 transcripts of 3 parts each): psent3n + floor 2, psent3n with the current grammar, base + floor 2
#  standard sets, floor 2 (psent3n, base); then 16k parts and floor 4.
# Tags differ per call: v5_contr_watch2.sh stops on "<TAG> NSWEEP DONE". q38 contradiction per run on GPU1 (port 8791).
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
R=reports/p0.txt; M=/media/big-disk-2/bolt4gb/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf; G=/home/luigi/models/v5-dpo-sent3n/step1026/lora.gguf
LONG="mslong alilong ivlong"; STD="ali20 msdev q12"
until grep -q "CTX DONE" reports/s2/ctx.txt 2>/dev/null || ! kill -0 ${WAIT_PID:-1} 2>/dev/null; do sleep 60; done
echo "$(date +%H:%M) P0 start" >> $R
A=""; for t in P3N PBQ; do for d in msdev q12 ali20; do for v in u r1 r2; do C=mv2eq$t-$d-$v; A="$A data/qa_s40_cal/$d runs/student/$C reports/dev_d3/$C.json"; done; done; done
CUDA_VISIBLE_DEVICES=0 ~/.venvs/d3/bin/python eval/qa_score_d3.py $A >> $R 2>&1
echo "$(date +%H:%M) P0b DONE" >> $R
run() {   # TAG LORA FLOOR "NS" "DOMS"   (FLOOR "" = current grammar)
  scripts/v5_contr_watch2.sh $1 > /dev/null 2>&1 &
  if [ -n "$3" ]; then export RD_LO_FLOOR=$3; else unset RD_LO_FLOOR; fi
  LORA=$2 scripts/v5_lora_eval.sh $1 $M "$4" "1 2 3 4" 8798 0 "$5"
  echo "$(date +%H:%M) $1 generated + d3" >> $R
}
run ps3nf2L $G 2 32 "$LONG"
run ps3nL   $G "" 32 "$LONG"
run pbf2L   "" 2 32 "$LONG"
echo "$(date +%H:%M) LONG SETS DONE" >> $R
run ps3nf2  $G 2 32 "$STD"
run pbf2    "" 2 32 "$STD"
run ps3nf2x $G 2 16 "$LONG $STD"
run ps3nf4L $G 4 32 "$LONG"
echo "P0 DONE $(date +%H:%M)" >> $R
