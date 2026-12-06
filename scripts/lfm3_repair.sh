#!/usr/bin/env bash
# 2026-11-05 masked DPO step 1: Qwen3.8-27B repairs contradicted sentences of the on-policy drafts (seeds with verdicts ready).
cd /home/luigi/meeting-summarizer
SEEDS=${SEEDS:-s1}
CUDA_VISIBLE_DEVICES=0,1 ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8637 \
  --max-context 32768 --kv-capacity auto --max-concurrency 8 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/repair_q38.log 2>&1 & SV=$!
until curl -sf localhost:8637/v1/models >/dev/null; do sleep 5; kill -0 $SV 2>/dev/null || { echo "server died"; exit 1; }; done
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
python3 distill/repair_drafts.py --url http://127.0.0.1:8637/v1 --model q38 --tag p500f1 --seeds $SEEDS --parallel 8
kill $SV; wait $SV
echo REPAIR DONE
