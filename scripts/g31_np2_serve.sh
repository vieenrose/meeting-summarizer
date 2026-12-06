#!/usr/bin/env bash
# 2026-11-03 Gemma-4-31B Q4_0 on GPU0, 2 slots x 32k (whole-transcript one-pass); normal mode is -np 8 (8k/slot)
CUDA_VISIBLE_DEVICES=0 exec /home/luigi/llama.cpp-lfm3/build-cuda/bin/llama-server -m /media/big-disk-2/lfm3_screen_judge/gemma-4-31B_q4_0-it.gguf --jinja -ngl 99 -c 65536 -np 2 -fa on -ctk q8_0 -ctv q8_0 --port 8635
