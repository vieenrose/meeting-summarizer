#!/usr/bin/env bash
# 2026-11-05 synthetic mixed meetings pilot, teacher Qwen3.8-27B; waits for the GPU-free judging phase of lfm3_dev500f_k3.sh.
cd /home/luigi/meeting-summarizer
until [ "$(grep -c 'GEN DONE' reports/lfm3_dev500f.txt 2>/dev/null)" -ge 2 ]; do sleep 30; done
CUDA_VISIBLE_DEVICES=0,1 ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8636 \
  --max-context 32768 --kv-capacity auto --max-concurrency 4 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/synth_q38.log 2>&1 & SV=$!
until curl -sf localhost:8636/v1/models >/dev/null; do sleep 5; kill -0 $SV 2>/dev/null || { echo "server died"; exit 1; }; done
python3 scripts/synth_meeting.py --url http://127.0.0.1:8636/v1 --model q38 --out data/synth --n 6 --seed 0 --parallel 4
kill $SV; wait $SV
echo SYNTH PILOT DONE
