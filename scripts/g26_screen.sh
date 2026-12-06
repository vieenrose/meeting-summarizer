#!/usr/bin/env bash
# 2026-11-02 zero-shot screen of Gemma-4-26B-A4B-it (Google QAT Q4_0 GGUF) with the lfm3/bolt protocol (q12/ali20/MS-dev, nj25, Haiku tx judge).
set -uo pipefail
cd /home/luigi/meeting-summarizer; M=/media/big-disk-2/g26
hf download google/gemma-4-26B-A4B-it-qat-q4_0-gguf gemma-4-26B_q4_0-it.gguf --local-dir $M > logs/g26_dl.log 2>&1 || { echo "g26 dl failed" >> reports/lfm3.txt; exit 1; }
bash scripts/lfm3_eval.sh g26q4 $M/gemma-4-26B_q4_0-it.gguf 8181
