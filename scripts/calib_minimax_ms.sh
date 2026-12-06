#!/usr/bin/env bash
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub CHAT_API_KEY=$(cat ~/.secrets/nvidia_nim_key)
python3 eval/judge_prose_tx.py --candidate runs/teacher/q38-p500b-train-ms-s1 --split data/calib_ms8.json --transcripts data/moneyshow/transcripts \
  --judge-url https://integrate.api.nvidia.com/v1 --judge-model minimaxai/minimax-m3.1-flash --parallel 2 --out reports/calib/minimax_ms8.json > logs/calib_minimax.log 2>&1
echo "$(date +%m-%d\ %H:%M) MINIMAX CALIB DONE" >> reports/calib/README.txt
