#!/usr/bin/env bash
# 2026-11-05 synthetic mixed meetings around the 2 h target (requested 60/90/100 min come out about 1.45x longer), teacher Qwen3.8-27B.
cd /home/luigi/meeting-summarizer
CUDA_VISIBLE_DEVICES=0,1 ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8638 \
  --max-context 32768 --kv-capacity auto --max-concurrency 4 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/synth2h_q38.log 2>&1 & SV=$!
until curl -sf localhost:8638/v1/models >/dev/null; do sleep 5; kill -0 $SV 2>/dev/null || { echo "server died"; exit 1; }; done
python3 scripts/synth_meeting.py --url http://127.0.0.1:8638/v1 --model q38 --out data/synth2h --n 12 --seed 1 --parallel 4 --minutes 60 90 100
kill $SV; wait $SV
echo SYNTH 2H DONE
