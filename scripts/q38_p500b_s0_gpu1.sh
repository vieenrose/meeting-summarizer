#!/usr/bin/env bash
# GPU1 helper for s0: ivod then a4b (reverse of GPU0 order); finished files are skipped by onepass_summary.
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
CUDA_VISIBLE_DEVICES=1 ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8637 \
  --max-context 98304 --kv-capacity auto --max-concurrency 2 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/q38_p500b_s0_gpu1_server.log 2>&1 & SV=$!
until curl -sf localhost:8637/v1/models >/dev/null; do sleep 5; kill -0 $SV 2>/dev/null || { echo "gpu1 server died"; exit 1; }; done
for S in "ivod data/split_1ptrain_ivod.json data/v2/transcripts" "a4b data/split_a4train_b.json data/aishell4/transcripts"; do read P SP TR <<< "$S"
  python3 eval/onepass_summary.py --url http://127.0.0.1:8637/v1 --model q38 --prose500b --max-tokens 1200 --parallel 2 --temperature 0.2 --split $SP --transcripts $TR --out runs/teacher/q38-p500b-train-$P-s0 >> logs/q38_p500b_s0_gpu1_gen.log 2>&1
done
kill $SV; echo "$(date +%m-%d\ %H:%M) GPU1 s0 helper DONE" | tee -a reports/q38_p500b_train.txt
