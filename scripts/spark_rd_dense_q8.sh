#!/bin/bash
# 2026-11-10 stage C read: rdsft3p1 seeds 2-5 and control rdsft1p1 seeds 4-5, unified length rule, grammar + plan.
cd ~/meeting-summarizer; BIN=~/llama.cpp-lfm3/build-cuda/bin; R=reports/spark_rdb.txt

curl -sf localhost:8791/v1/models >/dev/null || { CUDA_VISIBLE_DEVICES=1 nohup ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8791 --max-context 16384 --kv-capacity auto --max-concurrency 8 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/rdb/q38_dense.log 2>&1 & }
until curl -sf localhost:8791/v1/models >/dev/null; do sleep 5; done
for M in "rdsft3p1|--rd-plan|s2:SEEDX=2 s3:SEEDX=3 s4:SEEDX=4 s5:SEEDX=5" "rdsft1p1|--rd-plan|u85s4:SEEDX=4 u85s5:SEEDX=5"; do IFS='|' read T FLG AR <<< "$M"
  CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m ~/spark-rd/spark-$T.gguf --jinja -ngl 999 -c 262144 --parallel 4 --no-context-shift --reasoning off --port 8798 > logs/cov/srv_dense.log 2>&1 & G=$!
  until curl -sf localhost:8798/v1/models >/dev/null; do sleep 3; kill -0 $G 2>/dev/null || { echo "dense server died $T" >> reports/spark_rddense.txt; exit 1; }; done
  echo "-- $T (Q4) + grammar $FLG, $(date -u +%H:%M)" >> reports/spark_rddense.txt
  ARMS=(); for x in $AR; do ARMS+=("${x%%:*}|${x#*:}|msdev q12 ali20"); done
  PORT=8798 PFX=$T FL="$FLG" bash scripts/spark_rd_dense.sh "${ARMS[@]}"
  kill $G; wait $G 2>/dev/null
done; echo "DENSE8 DONE $(date -u +%H:%M)" >> reports/spark_rddense.txt
