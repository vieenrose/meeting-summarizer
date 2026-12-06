#!/usr/bin/env bash
# Calibration of GLM-5.3-flash (NVIDIA NIM) as judge vs Haiku on MS train s1 (same candidates, same split).
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub CHAT_API_KEY=$(cat ~/.secrets/nvidia_nim_key)
mkdir -p reports/calib
python3 eval/judge_prose_tx.py --candidate runs/teacher/q38-p500b-train-ms-s1 --judge-url https://integrate.api.nvidia.com/v1 --judge-model z-ai/glm-5.3-flash --parallel 1 \
  --split data/split_1ptrain_ms.json --transcripts data/moneyshow/transcripts --out reports/calib/glm_ms_s1.json > logs/calib_glm_ms.log 2>&1
echo "$(date +%m-%d\ %H:%M) CALIB GLM MS DONE" >> reports/calib/README.txt
