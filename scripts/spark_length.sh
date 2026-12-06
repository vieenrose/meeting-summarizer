#!/usr/bin/env bash
# 2026-11-07 Length arms on Spark 1.7B, one seed: t=zero-shot, cut sentence dropped + filler stripped; g=500G prompt, cut sentence dropped; gc=g capped at 650 chars.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub; R=reports/spark_length.txt; BIN=~/llama.cpp-lfm3/build-cuda/bin
CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m /media/big-disk-2/spark/Spark-X2.6-1.7B-Q4_K_M.gguf --jinja -ngl 999 -c 98304 --no-context-shift --reasoning off --port 8792 > logs/len_srv.log 2>&1 & G=$!
CUDA_VISIBLE_DEVICES=1 ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8791 --max-context 16384 --kv-capacity auto --max-concurrency 8 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/len_q38.log 2>&1 & Q=$!
until curl -sf localhost:8791/v1/models >/dev/null && curl -sf localhost:8792/v1/models >/dev/null; do sleep 5; kill -0 $Q 2>/dev/null && kill -0 $G 2>/dev/null || { echo server died >> $R; exit 1; }; done
J() { python3 eval/judge_prose_tx.py --candidate runs/student/$1 --judge-url haiku --judge-model haiku --parallel 4 --retrieve-uncited --split $2 --transcripts $3 --out reports/spark/$1.json 2>&1 | tail -n 1 >> $R
  python3 eval/judge_prose.py --units --candidate runs/student/$1 --split $2 --gold $4 --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 8 --out reports/coverage/$1.json 2>&1 | tail -n 1 >> $R; }
for S in "msdev data/split_msdev.json data/moneyshow/transcripts runs/v2/ms-gold-dev" "q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000" "ali20 data/split_ali20.json data/alimeeting/transcripts runs/v2/ali-gold"; do read P SP TR GO <<< "$S"
  python3 eval/onepass_summary.py --url http://127.0.0.1:8792/v1 --model spark --prose500g --max-tokens 1000 --seed 1 --split $SP --transcripts $TR --out runs/student/spgraw-$P > logs/spgraw-$P.out 2>&1
  python3 eval/trim_summary.py runs/student/sparkf1.7B-$P runs/student/spt-$P --strip
  python3 eval/trim_summary.py runs/student/spgraw-$P runs/student/spg-$P
  python3 eval/trim_summary.py runs/student/spgraw-$P runs/student/spgc-$P --cap 650
  for A in spt spg spgc; do J $A-$P $SP $TR $GO; done
done; kill $G $Q; echo LENGTH DONE >> $R
