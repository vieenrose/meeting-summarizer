#!/usr/bin/env bash
# PLE ablation (user, 2026-10-05): E2B v11 Q4_0 GGUF vs the same file with a constant per_layer_token_embd
# (distill/ablate_ple.py), read at 4k on the 13 quick sessions, judged like the 2B screen.
set -uo pipefail
cd /home/luigi/meeting-summarizer
until grep -qE "E4B DPO2 DONE|FAILED" reports/e4b_dpo2.txt 2>/dev/null; do sleep 60; done
R=reports/ple_ablation.txt
DEPLOY="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096"
for tag in e2b-v11-plenumbers e2b-v11-plecontrol; do
  pkill -f "[s]erved-model-name judge"; kill $(cat logs/dev_student.pid) 2>/dev/null
  until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)" -lt 2000 ]; do sleep 5; done
  echo "== $tag" | tee -a $R
  env SERVER_ARGS=--skip-chat-parsing STUDENT_CTX=16384 MODEL=$PWD/runs/ablate/$tag.gguf PREFIX=q12 SPLIT=data/split_rt_quick12.json \
    bash scripts/rt_dev.sh abl-$tag $DEPLOY 2>&1 | tee -a $R
done
echo "PLE TARGETED DONE $(date)" | tee -a $R
