#!/bin/bash
# 2026-11-10 after "rdsft2p DONE": dense-meeting length arms on rdsft21 and rdsft2p1 (Q4, grammar), own server 8798 on GPU0, q38 on GPU1 (8791).
cd ~/meeting-summarizer; BIN=~/llama.cpp-lfm3/build-cuda/bin; R=reports/spark_rdb.txt

curl -sf localhost:8791/v1/models >/dev/null || { CUDA_VISIBLE_DEVICES=1 nohup ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8791 --max-context 16384 --kv-capacity auto --max-concurrency 8 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/rdb/q38_dense.log 2>&1 & }
until curl -sf localhost:8791/v1/models >/dev/null; do sleep 5; done
for M in "rdsft1p1|--rd-plan"; do IFS='|' read T FLG <<< "$M"
  CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m ~/spark-rd/spark-$T.gguf --jinja -ngl 999 -c 262144 --parallel 4 --no-context-shift --reasoning off --port 8798 > logs/cov/srv_dense.log 2>&1 & G=$!
  until curl -sf localhost:8798/v1/models >/dev/null; do sleep 3; kill -0 $G 2>/dev/null || { echo "dense server died $T" >> reports/spark_rddense.txt; exit 1; }; done
  echo "-- $T (Q4) + grammar $FLG, $(date -u +%H:%M)" >> reports/spark_rddense.txt
  PORT=8798 PFX=$T FL="$FLG" bash scripts/spark_rd_dense.sh "s2|SEEDX=2|msdev ali20" "s3|SEEDX=3|msdev ali20" "u85s2|RD_LEN_A=800 RD_LEN_B=500 SEEDX=2|msdev q12 ali20" "u85s3|RD_LEN_A=800 RD_LEN_B=500 SEEDX=3|msdev q12 ali20"
  kill $G; wait $G 2>/dev/null
done; echo "DENSE7 DONE $(date -u +%H:%M)" >> reports/spark_rddense.txt
