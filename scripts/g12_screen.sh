#!/usr/bin/env bash
# 2026-11-02 zero-shot screen of Gemma-4-12B-it (dense; Google QAT Q4_0 GGUF), same protocol as g26q4.
set -uo pipefail
cd /home/luigi/meeting-summarizer; M=/media/big-disk-2/g12; mkdir -p $M
hf download google/gemma-4-12B-it-qat-q4_0-gguf gemma-4-12b-it-qat-q4_0.gguf --local-dir $M > logs/g12_dl.log 2>&1 || { echo "g12 dl failed" >> reports/g26.txt; exit 1; }
EVAL_GPUS=0,1 bash scripts/lfm3_eval.sh g12q4 $M/gemma-4-12b-it-qat-q4_0.gguf 8182
