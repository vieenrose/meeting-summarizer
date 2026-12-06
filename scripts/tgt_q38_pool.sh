#!/usr/bin/env bash
# 2026-11-11 second target source: q38 (98k ctx) on the same pool; best of {go, q38} per session chosen later.
cd ~/meeting-summarizer; export RD_SENT_CHARS=36 RD_LEN_A=800 RD_LEN_B=500
for s in alimeeting:data/alimeeting/transcripts aishell4:data/aishell4/transcripts moneyshow:data/moneyshow/transcripts ivod:data/v2/transcripts; do IFS=: read D TR <<< "$s"
  python3 eval/tgt_go.py data/split_rdb_$D.json $TR data/qa_pool/$D runs/tgtq/$D --parallel 8 --model q38 --url http://127.0.0.1:8791/v1/chat/completions > logs/tgt_q38_$D.log 2>&1; done
echo "TGTQ DONE $(date +%H:%M)"
