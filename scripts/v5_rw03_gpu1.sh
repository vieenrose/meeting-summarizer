#!/usr/bin/env bash
# 2026-11-15 candidate 2 test on GPU1 while psent2L trains: Bolt check+rewrite of bolt32T24 n32k dev runs, d3, then q38 back + contr.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
M=/media/big-disk-2/bolt4gb/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf; LL=$HOME/llama.cpp-lfm3; R=reports/v5_nsweep.txt
Q=$(pgrep -f "^/home/luigi/ninfer.*--port 8791"); kill $Q; while kill -0 $Q 2>/dev/null; do sleep 5; done
CUDA_VISIBLE_DEVICES=1 $LL/build-cuda/bin/llama-server -m $M --jinja -ngl 999 -c 32768 --parallel 4 --reasoning off --port 8799 > logs/v5dpo/srv_rw03.log 2>&1 & S=$!
until curl -sf localhost:8799/health >/dev/null; do sleep 5; kill -0 $S 2>/dev/null || { echo "rw server died" >> $R; break; }; done
A=""
for d in ali20 msdev q12; do
  case $d in msdev) TR=data/moneyshow/transcripts;; q12) TR=data/v2/transcripts;; ali20) TR=data/alimeeting/transcripts;; esac
  for s in 1 2 3 4; do
    C=bolt32T24rw03-n32k-$d-s$s
    python3 distill/v5_check_rewrite.py runs/student/bolt32T24-n32k-$d-s$s runs/student/$C $TR --thr 0.3 >> logs/v5dpo/rw03.log 2>&1
    echo "$(date +%H:%M) $(tail -1 logs/v5dpo/rw03.log) | $(python3 eval/rd_shape.py $TR $C)" >> $R
    A="$A data/qa_s40_cal/$d runs/student/$C reports/dev_d3/$C.json"
  done
done
kill $S; wait $S
CUDA_VISIBLE_DEVICES=1 ~/.venvs/d3/bin/python eval/qa_score_d3.py $A >> $R 2>&1
CUDA_VISIBLE_DEVICES=1 nohup /home/luigi/ninfer/build/apps/ninfer-serve /home/luigi/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8791 --max-context 98304 --kv-capacity auto --max-concurrency 8 --max-pending-requests 64 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 >> logs/q38_98k.log 2>&1 &
until curl -sf localhost:8791/v1/models >/dev/null; do sleep 10; done
echo "$(date +%H:%M) q38 back after rw" >> $R
for d in ali20 msdev q12; do
  case $d in msdev) SP=data/split_msdev.json; TR=data/moneyshow/transcripts;; q12) SP=data/split_rt_quick12.json; TR=data/v2/transcripts;; ali20) SP=data/split_ali20.json; TR=data/alimeeting/transcripts;; esac
  for s in 1 2 3 4; do C=bolt32T24rw03-n32k-$d-s$s
    python3 eval/judge_prose_tx.py --candidate runs/student/$C --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --retrieve-uncited --split $SP --transcripts $TR --out reports/v5_contr/$C.json 2>&1 | tail -1 >> reports/v5_nsweep_contr.txt
  done
done
echo "V5 RW03 DONE $(date +%H:%M)" >> $R
