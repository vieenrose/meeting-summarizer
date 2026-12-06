#!/usr/bin/env bash
# 2026-11-16 second q38 judge on GPU0 (port 8792) once the dev+ generation of TAG is done; judges the dev+ runs of TAG
# (scripts/v5_dp_contr.sh, line-bounded units), then stops ITS OWN server. The q38 of port 8791 (GPU1) is never touched.
# usage: scripts/q38_gpu0.sh TAG
cd ~/meeting-summarizer; TAG=$1; L=logs/q38_gpu0.log
until grep -q "^$TAG GEN DONE\|^$TAG server died" reports/v5_dp.txt; do sleep 60; done
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)" -lt 3000 ]; do sleep 30; done
CUDA_VISIBLE_DEVICES=0 nohup /home/luigi/ninfer/build/apps/ninfer-serve /home/luigi/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8792 \
  --max-context 98304 --kv-capacity auto --max-concurrency 8 --max-pending-requests 64 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > $L 2>&1 & SV=$!
n=0; until curl -sf http://127.0.0.1:8792/v1/models > /dev/null || ! kill -0 $SV 2>/dev/null || [ $n -ge 60 ]; do sleep 10; n=$((n+1)); done
curl -sf http://127.0.0.1:8792/v1/models > /dev/null || { echo "$(date +%H:%M) q38 gpu0 failed to start" >> reports/v5_dp_contr.txt; kill $SV 2>/dev/null; exit 1; }
JURL=http://127.0.0.1:8792/v1 PAR=6 scripts/v5_dp_contr.sh $TAG
kill $SV; wait $SV 2>/dev/null; echo "$(date +%H:%M) q38 gpu0 stopped" >> reports/v5_dp_contr.txt
