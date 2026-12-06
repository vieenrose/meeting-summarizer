#!/usr/bin/env bash
# LFM2.5-2.6B rerun with the lfm-nothink template (the "auto" template masked the reply's first tokens).
set -uo pipefail
cd /home/luigi/meeting-summarizer
o=runs/sft/lfm25-2.6b-nt; R=reports/screen_2b.txt; PY=~/.venvs/vllm/bin/python
e=0
CUDA_VISIBLE_DEVICES=0 $PY distill/merge_agent_lora.py --base LiquidAI/LFM2.5-2.6B --adapter $o/lora/epoch$e --out $o/ft-q4_0.gguf \
  > logs/merge_lfm25-nt.log 2>&1 || { echo "LFM NT FAILED merge" >> $R; exit 1; }
env SERVER_ARGS="--skip-chat-parsing --chat-template-file $PWD/runs/sft/lfm25-2.6b/nothink.jinja" STUDENT_CTX=16384 \
  MODEL=$PWD/$o/ft-q4_0.gguf PREFIX=q12 SPLIT=data/split_rt_quick12.json bash scripts/rt_dev.sh lfm25-2.6b-nt \
  --harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 \
  --restart-journal-tokens 1200 --ctx 4096 >> $R 2>&1
echo "LFM NT DONE" >> $R
