#!/usr/bin/env bash
# 2026-11-07 Same-bench bar: mobile-v2 (OPD1 E2B/E4B) re-judged with the fixed judges; Spark 1.7B length curve (prompt length only, 3000-token cap, trim + strip), one seed.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub; R=reports/spark_bar.txt; BIN=~/llama.cpp-lfm3/build-cuda/bin
CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m /media/big-disk-2/spark/Spark-X2.6-1.7B-Q4_K_M.gguf --jinja -ngl 999 -c 98304 --no-context-shift --reasoning off --port 8792 > logs/bar_srv.log 2>&1 & G=$!
CUDA_VISIBLE_DEVICES=1 ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8791 --max-context 16384 --kv-capacity auto --max-concurrency 8 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/bar_q38.log 2>&1 & Q=$!
until curl -sf localhost:8791/v1/models >/dev/null && curl -sf localhost:8792/v1/models >/dev/null; do sleep 5; kill -0 $Q 2>/dev/null && kill -0 $G 2>/dev/null || { echo server died >> $R; exit 1; }; done
J() { python3 eval/judge_prose_tx.py --candidate runs/student/$1 --judge-url haiku --judge-model haiku --parallel 4 --retrieve-uncited --split $2 --transcripts $3 --out reports/spark/$1.json 2>&1 | tail -n 1 >> $R
  python3 eval/judge_prose.py --units --candidate runs/student/$1 --split $2 --gold $4 --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 8 --out reports/coverage/$1.json 2>&1 | tail -n 1 >> $R; }
for S in "msdev data/split_msdev.json data/moneyshow/transcripts runs/v2/ms-gold-dev" "q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000" "ali20 data/split_ali20.json data/alimeeting/transcripts runs/v2/ali-gold"; do read P SP TR GO <<< "$S"
  for M in e2bOPD e4bOPD; do J $P-$M $SP $TR $GO; done
  for L in "1000 800 至 1000" "2000 1500 至 2000"; do read N LR <<< "$L"
    python3 eval/onepass_summary.py --url http://127.0.0.1:8792/v1 --model spark --prose500f --len-range "$LR" --max-tokens 3000 --seed 1 --split $SP --transcripts $TR --out runs/student/splraw$N-$P > logs/splraw$N-$P.out 2>&1
    python3 eval/trim_summary.py runs/student/splraw$N-$P runs/student/spl$N-$P --strip; J spl$N-$P $SP $TR $GO
  done
done; kill $G $Q; echo BAR DONE >> $R
