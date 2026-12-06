#!/bin/bash
# 2026-11-03 last session ivod_16683 (142k LFM3 tokens, >150k Qwen tokens): server at 200k context, 3 samples.
cd ~/meeting-summarizer
CUDA_VISIBLE_DEVICES=1 ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8637 --max-context 200000 \
  --kv-capacity auto --max-concurrency 1 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/q38_p500_long_200000.log 2>&1 & SV=$!
until curl -sf localhost:8637/v1/models >/dev/null; do sleep 5; kill -0 $SV 2>/dev/null || { echo SERVER FAILED; exit 1; }; done
echo '{"heldout":["ivod_16683"]}' > data/split_p500_long1.json
for sfx in "" -s1 -s2; do
  T=0.2; S=-1; [ -n "$sfx" ] && { T=0.7; S=${sfx#-s}; }
  python3 eval/onepass_summary.py --url http://127.0.0.1:8637/v1 --model q38 --prose500 --max-tokens 1200 --parallel 1 --temperature $T --seed $S \
    --split data/split_p500_long1.json --transcripts data/v2/transcripts --out runs/teacher/q38-p500-train-ivod$sfx
done
kill $SV; echo "LONG1 DONE"
