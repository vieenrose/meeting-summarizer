#!/usr/bin/env bash
# 2026-11-04 one-fact-per-sentence prompt (prose500f), 3 samples (T0.7 seeds 1,2,3) on all train splits. Generation only (local, no quota); judging is a separate step.
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
CUDA_VISIBLE_DEVICES=0,1 ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8636 \
  --max-context 98304 --kv-capacity auto --max-concurrency 2 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/q38_p500f_train_server.log 2>&1 & SV=$!
until curl -sf localhost:8636/v1/models >/dev/null; do sleep 5; kill -0 $SV 2>/dev/null || { echo "server died"; exit 1; }; done
for s in 1 2 3; do
 for S in "ms data/split_1ptrain_ms.json data/moneyshow/transcripts" "ali data/split_1ptrain_ali.json data/alimeeting/transcripts" \
          "a4a data/split_a4train_a.json data/aishell4/transcripts" "a4b data/split_a4train_b.json data/aishell4/transcripts" \
          "ivod data/split_1ptrain_ivod.json data/v2/transcripts"; do read P SP TR <<< "$S"
  python3 eval/onepass_summary.py --url http://127.0.0.1:8636/v1 --model q38 --prose500f --max-tokens 1200 --parallel 2 --temperature 0.7 --seed $s --split $SP --transcripts $TR --out runs/teacher/q38-p500f-train-$P-s$s >> logs/q38_p500f_train_gen.log 2>&1
 done
done
kill $SV; echo "$(date +%m-%d\ %H:%M) P500F TRAIN GEN DONE" | tee -a reports/q38_p500f_train.txt
