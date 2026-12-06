#!/usr/bin/env bash
# 2026-11-14 temporary q38 on GPU0 (idle until psent3n eval) so the waiting psent3 contradiction watch runs now.
# Killed when psent3 contradiction is done (12 json) or when sent3n training nears its end (step >= 990), before v5_sent3n.sh starts q38 on GPU1.
cd ~/meeting-summarizer
CUDA_VISIBLE_DEVICES=0 /home/luigi/ninfer/build/apps/ninfer-serve /home/luigi/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8791 --max-context 98304 --kv-capacity auto --max-concurrency 8 --max-pending-requests 64 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 >> logs/q38_gpu0_tmp.log 2>&1 & Q=$!
echo "$(date +%H:%M) q38 tmp GPU0 pid $Q" >> reports/v5_nsweep.txt
while kill -0 $Q 2>/dev/null; do
  n=$(ls reports/v5_contr/psent3-n32k-*.json 2>/dev/null | wc -l)
  s=$(grep -o "step [0-9]*/1026" logs/v5dpo/sent3n.log | tail -1 | grep -o "[0-9]*/" | tr -d /)
  [ "$n" -ge 12 ] || [ "${s:-0}" -ge 990 ] && break
  sleep 60
done
kill $Q; wait $Q 2>/dev/null; echo "$(date +%H:%M) q38 tmp GPU0 stopped (psent3 contr files $n)" >> reports/v5_nsweep.txt
