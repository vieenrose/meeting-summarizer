#!/usr/bin/env bash
# 2026-11-11 Spark targets: RD+plan prompt + budgeted questionnaire facts, deepseek-v4.1-flash on Go, 4 pool sets at once.
cd ~/meeting-summarizer; export RD_SENT_CHARS=36 RD_LEN_A=800 RD_LEN_B=500; P=()
for s in aishell4:data/aishell4/transcripts alimeeting:data/alimeeting/transcripts ivod:data/v2/transcripts moneyshow:data/moneyshow/transcripts; do IFS=: read D TR <<< "$s"
  python3 eval/tgt_go.py data/split_rdb_$D.json $TR data/qa_pool/$D runs/tgt/$D --parallel 12 > logs/tgt_go_$D.log 2>&1 & P+=($!); done
for p in "${P[@]}"; do wait $p; done; echo "TGT DONE $(date +%H:%M)"; ls runs/tgt/*/ | wc -l
