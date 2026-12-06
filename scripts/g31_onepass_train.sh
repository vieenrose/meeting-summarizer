#!/usr/bin/env bash
# 2026-11-02 Gemma-4-31B Q4 one-pass targets on train sessions (teacher chosen by user), shortest first.
cd /home/luigi/meeting-summarizer
CUDA_VISIBLE_DEVICES=0,1 ~/llama.cpp-lfm3/build-cuda/bin/llama-server -m /media/big-disk-2/lfm3_screen_judge/gemma-4-31B_q4_0-it.gguf --jinja -ngl 99 -c 131072 -np 1 -fa on -ctk q8_0 -ctv q8_0 --port 8635 > logs/g31_train_server.log 2>&1 & SV=$!
until curl -sf localhost:8635/v1/models >/dev/null; do sleep 5; kill -0 $SV || exit 1; done
for S in "ms data/moneyshow/transcripts" "ali data/alimeeting/transcripts" "ivod data/v2/transcripts"; do read T TR <<< "$S"
  python3 eval/onepass_summary.py --url http://127.0.0.1:8635/v1 --model g31 --split data/split_1ptrain_$T.json --transcripts $TR --out runs/teacher/g31-1p-train-$T
done
echo "G31 TRAIN GEN DONE"; kill $SV
