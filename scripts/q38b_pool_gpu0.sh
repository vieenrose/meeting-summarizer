#!/usr/bin/env bash
# 2026-11-11 GPU0 idle: second q38 instance (port 8792) writes the second q38 RD sample on the pool (calibration of the 40-question pool questionnaire)
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub RD_SENT_CHARS=36 RD_LEN_A=800 RD_LEN_B=500; R=reports/q38b_pool.txt
CUDA_VISIBLE_DEVICES=0 ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8792 --max-context 98304 --kv-capacity auto --max-concurrency 8 --max-pending-requests 64 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/q38_gpu0.log 2>&1 & G=$!
until curl -sf localhost:8792/v1/models >/dev/null; do sleep 5; kill -0 $G 2>/dev/null || { echo "server died" >> $R; exit 1; }; done
for s in moneyshow:data/moneyshow/transcripts ivod:data/v2/transcripts alimeeting:data/alimeeting/transcripts aishell4:data/aishell4/transcripts; do IFS=: read D TR <<< "$s"
  python3 eval/tgt_go.py data/split_rdb_$D.json $TR /nonexistent runs/student/q38rdB-pool-$D --parallel 6 --model q38 --url http://127.0.0.1:8792/v1/chat/completions > logs/rdb/q38rdB-pool-$D.out 2>&1
  echo "gen q38rdB-pool-$D $(ls runs/student/q38rdB-pool-$D | wc -l) $(date +%H:%M)" >> $R; done
kill $G; wait $G 2>/dev/null; echo "Q38B DONE $(date +%H:%M)" >> $R
