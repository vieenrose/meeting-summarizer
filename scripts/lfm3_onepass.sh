#!/usr/bin/env bash
# 2026-11-02 LFM3-1.7B Q4_0 one-pass whole-transcript summary on 3 domains (host GPU, same GGUF as A53 run).
cd /home/luigi/meeting-summarizer
CUDA_VISIBLE_DEVICES=0 ~/llama.cpp-lfm3/build-cuda/bin/llama-server -m runs/lfm3_screen/models/LFM3-1.7B-QAD-Q4_0.gguf --jinja -ngl 99 -c 65536 -fa on -ctk q4_0 -ctv q4_0 --port 8633 > logs/lfm3_onepass_server.log 2>&1 & SV=$!
until curl -sf localhost:8633/v1/models >/dev/null; do sleep 3; done
bash scripts/bonsai_onepass_arm.sh lfm3q4 http://127.0.0.1:8633/v1
kill $SV
