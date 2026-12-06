#!/usr/bin/env bash
# 2026-11-16 #81: dev+ check of the mobile grid with activation scales recalibrated on the RD rows (/dev/shm/g0m_mobile4a, RD val loss 5.01 vs 5.24).
# Same sets, seeds and judge as g0mobr. Closes the PTQ question: the only variant not judged on dev+.
set -uo pipefail
cd /home/luigi/meeting-summarizer; PY=~/.venvs/vllm/bin/python; R=reports/v5_g0m_mobile.txt; mkdir -p /dev/shm/g0matmp
CUDA_VISIBLE_DEVICES=0 $PY distill/export_mobile.py --base /dev/shm/g0m_mobile4a --ref-config /media/big-disk-2/bolt/bf16 --tmp /dev/shm/g0matmp --gguf-out /dev/shm/g0moba.gguf > logs/export_g0m_mobile_a.log 2>&1 \
  || { echo "g0moba export failed" >> $R; exit 1; }
rm -rf /dev/shm/g0matmp; echo "g0moba gguf $(date +%H:%M)" >> $R
scripts/v5_dp_eval.sh g0moba /dev/shm/g0moba.gguf "1 2" 8797 0 "dpivod dpali dpa4" > logs/v5_dp_eval_g0moba.out 2>&1
echo "G0MOBA EVAL DONE $(date +%H:%M)" >> $R
