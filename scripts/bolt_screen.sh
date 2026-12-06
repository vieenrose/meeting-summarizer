#!/usr/bin/env bash
# 2026-10-30 zero-shot screen of nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 (Gemma-4-E4B post-trained by NVIDIA) as a candidate
# base to replace the E4B mobile FT; same protocol as the LFM3 screen (scripts/lfm3_eval.sh), Q4_0 GGUF on GPU0.
set -uo pipefail
cd /home/luigi/meeting-summarizer; M=/media/big-disk-2/bolt; mkdir -p $M
hf download nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 --local-dir $M/bf16 > logs/bolt_dl.log 2>&1 || { echo "dl failed" >> reports/lfm3.txt; exit 1; }
python3 /home/luigi/llama.cpp-lfm3/convert_hf_to_gguf.py $M/bf16 --outtype bf16 --outfile $M/bolt-bf16.gguf > logs/bolt_conv.log 2>&1 || { echo "bolt convert failed" >> reports/lfm3.txt; exit 1; }
/home/luigi/llama.cpp-lfm3/build-cuda/bin/llama-quantize $M/bolt-bf16.gguf $M/bolt-Q4_0.gguf Q4_0 > logs/bolt_q.log 2>&1 || { echo "bolt quant failed" >> reports/lfm3.txt; exit 1; }
bash scripts/lfm3_eval.sh bolt0 $M/bolt-Q4_0.gguf 8171
