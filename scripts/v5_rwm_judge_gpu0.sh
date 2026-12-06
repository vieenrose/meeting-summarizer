#!/usr/bin/env bash
# 2026-11-15: second q38 on GPU0 (port 8792) to judge cascade rewrite while GPU1 q38 finishes rws/rws7.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
while pgrep -f "^bash scripts/v5_rwm_gpu0.sh" >/dev/null; do sleep 30; done
CUDA_VISIBLE_DEVICES=0 nohup /home/luigi/ninfer/build/apps/ninfer-serve /home/luigi/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8792 --max-context 98304 --kv-capacity auto --max-concurrency 8 --max-pending-requests 64 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 >> logs/q38_gpu0.log 2>&1 & Q=$!
until curl -sf localhost:8792/v1/models >/dev/null; do sleep 10; kill -0 $Q || exit 1; done
for d in ali20 msdev q12; do
  case $d in msdev) SP=data/split_msdev.json; TR=data/moneyshow/transcripts;; q12) SP=data/split_rt_quick12.json; TR=data/v2/transcripts;; ali20) SP=data/split_ali20.json; TR=data/alimeeting/transcripts;; esac
  for s in 1 2 3 4; do C=bolt32T24rwm-n32k-$d-s$s
    python3 eval/judge_prose_tx.py --candidate runs/student/$C --judge-url http://127.0.0.1:8792/v1 --judge-model q38 --parallel 8 --retrieve-uncited --split $SP --transcripts $TR --out reports/v5_contr/$C.json 2>&1 | tail -1 >> reports/v5_rwm_contr.txt
  done
done
kill $Q; wait $Q; echo "RWC CONTR DONE $(date +%H:%M)" >> reports/v5_rwm_contr.txt
