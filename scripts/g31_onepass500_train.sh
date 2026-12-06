#!/usr/bin/env bash
# 2026-11-02 Gemma-4-31B one-pass ~500-token targets (--len500); dev arms first, then train. Server on 8635 (start if absent).
cd /home/luigi/meeting-summarizer
if ! curl -sf localhost:8635/v1/models >/dev/null; then
  CUDA_VISIBLE_DEVICES=0,1 ~/llama.cpp-lfm3/build-cuda/bin/llama-server -m /media/big-disk-2/lfm3_screen_judge/gemma-4-31B_q4_0-it.gguf --jinja -ngl 99 -c 131072 -np 1 -fa on -ctk q8_0 -ctv q8_0 --port 8635 > logs/g31_train_server.log 2>&1 &
  until curl -sf localhost:8635/v1/models >/dev/null; do sleep 5; done
fi
G="python3 eval/onepass_summary.py --url http://127.0.0.1:8635/v1 --model g31 --len500 --max-tokens 1000"
$G --split data/split_msdev.json --transcripts data/moneyshow/transcripts --out runs/student/s5-msdev-g31len500
$G --split data/split_rt_quick12.json --transcripts data/v2/transcripts --out runs/student/s5-q12-g31len500
$G --split data/split_ali20.json --transcripts data/alimeeting/transcripts --out runs/student/s5-ali20-g31len500
for S in "ms data/moneyshow/transcripts" "ali data/alimeeting/transcripts" "ivod data/v2/transcripts"; do read T TR <<< "$S"
  $G --split data/split_1ptrain_$T.json --transcripts $TR --out runs/teacher/g31-1p500-train-$T
done
echo "G31 500 GEN DONE"
