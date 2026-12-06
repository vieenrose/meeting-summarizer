#!/usr/bin/env bash
# 2026-11-02 teacher screen for LFM3 one-pass SFT: Gemma-4-12B QAT Q4 one-pass on the 3 dev domains (same prompt as eval/onepass_summary.py).
cd /home/luigi/meeting-summarizer
CUDA_VISIBLE_DEVICES=0,1 ~/llama.cpp-lfm3/build-cuda/bin/llama-server -m /media/big-disk-2/g12/gemma-4-12b-it-qat-q4_0.gguf --jinja -ngl 99 -c 196608 -np 2 -fa on --port 8634 > logs/g12_onepass_server.log 2>&1 & SV=$!
until curl -sf localhost:8634/v1/models >/dev/null; do sleep 5; kill -0 $SV || exit 1; done
bash scripts/bonsai_onepass_arm.sh g12q4 http://127.0.0.1:8634/v1
kill $SV
