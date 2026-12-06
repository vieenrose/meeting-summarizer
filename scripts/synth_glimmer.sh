#!/usr/bin/env bash
# 2026-11-05 curiosity from the user: Muse Glimmer 30B (NVIDIA NIM) vs Qwen3.8-27B (local), same prompts and scenario seeds.
cd /home/luigi/meeting-summarizer
A="--n 3 --seed 2 --parallel 3 --minutes 60 --section-min 6 --facts-per 1至3 --mix-weights 45 45 10"
timeout 3600 python3 scripts/synth_meeting.py --url https://integrate.api.nvidia.com/v1 --key-file ~/.secrets/nvidia_nim_key --model meta/muse-glimmer-30b \
  --extra '{"reasoning_effort":"none"}' --max-tokens 16000 --out data/synth_glimmer/glimmer $A > logs/synth_glimmer_g.out 2>&1 &
G=$!
CUDA_VISIBLE_DEVICES=1 ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8639 \
  --max-context 32768 --kv-capacity auto --max-concurrency 4 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/synth_glimmer_q38.log 2>&1 & SV=$!
until curl -sf localhost:8639/v1/models >/dev/null; do sleep 5; kill -0 $SV 2>/dev/null || { echo "server died"; break; }; done
timeout 1800 python3 scripts/synth_meeting.py --url http://127.0.0.1:8639/v1 --model q38 --out data/synth_glimmer/q38 $A > logs/synth_glimmer_q.out 2>&1
kill $SV; wait $SV
wait $G
echo GLIMMER DONE
