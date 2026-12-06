#!/usr/bin/env bash
# h38 eval of the K2 r16n int4 QAT GGUF (Q4_0) on the host, same protocol as the r16n Q8_0 baseline.
set -uo pipefail
cd /home/luigi/meeting-summarizer
DEPLOY="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096"
env SERVER_ARGS="--skip-chat-parsing --chat-template-file $PWD/templates/k2_nothink.jinja" STUDENT_CTX=24576 \
  MODEL=$PWD/runs/sft/k2-r16n-qat4/ft-q4_0.gguf PREFIX=h38 SPLIT=data/split_rt_heldout38.json \
  bash scripts/rt_dev.sh k2-r16n-qat4-q4 $DEPLOY 2>&1 | tail -9 | tee -a reports/k2_r16n_qat.txt
echo "EVAL DONE $(date)" | tee -a reports/k2_r16n_qat.txt
