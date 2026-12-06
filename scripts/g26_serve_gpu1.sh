#!/usr/bin/env bash
# 2026-11-03 Gemma-4-26B-A4B QAT Q4_0 on GPU1, 2 slots x 32k, :8645 (one-pass length-compliance test vs dense 31B)
CUDA_VISIBLE_DEVICES=1 exec /home/luigi/llama.cpp-lfm3/build-cuda/bin/llama-server -m /media/big-disk-2/g26/gemma-4-26B_q4_0-it.gguf --jinja -ngl 99 -c 131072 -np 2 -fa on -ctk q8_0 -ctv q8_0 --port 8645
