#!/usr/bin/env bash
# 2026-11-11 the longest IVOD pool sessions overflow the 98 304-token q38 server → no q38 sample → empty calibrated sets. Larger context, one request at a time, GPU0.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub RD_SENT_CHARS=36 RD_LEN_A=800 RD_LEN_B=500; R=reports/q38_long.txt
CUDA_VISIBLE_DEVICES=0 ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8793 --max-context 196608 --kv-capacity auto --max-concurrency 1 --max-pending-requests 16 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/q38_gpu0_long.log 2>&1 & G=$!
until curl -sf localhost:8793/v1/models >/dev/null; do sleep 5; kill -0 $G 2>/dev/null || { echo "server died $(date +%H:%M)" >> $R; exit 1; }; done
for X in A B; do python3 eval/tgt_go.py data/split_rdb_ivod.json data/v2/transcripts /nonexistent runs/student/q38rd$X-pool-ivod --parallel 1 --model q38 --url http://127.0.0.1:8793/v1/chat/completions > logs/rdb/q38rd$X-pool-ivod-long.out 2>&1
  echo "long q38rd$X-pool-ivod $(ls runs/student/q38rd$X-pool-ivod | wc -l) $(date +%H:%M)" >> $R; done
kill $G; wait $G 2>/dev/null; echo "Q38LONG DONE $(date +%H:%M)" >> $R
