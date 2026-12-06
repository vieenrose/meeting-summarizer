#!/usr/bin/env bash
# 2026-10-30 Bolt-E4B onto Google's E4B mobile grid: float/embeddings/int8 re-quantized (bolt_to_mobile), linears GPTQ (--dense).
set -uo pipefail
cd /home/luigi/meeting-summarizer; PY=~/.venvs/vllm/bin/python; export CUDA_VISIBLE_DEVICES=0
[ -n "${SKIP_PRE:-}" ] || $PY distill/bolt_to_mobile.py --bolt /media/big-disk-2/bolt/bf16 --base /dev/shm/mobile4-tf --out /media/big-disk-2/bolt/pre > logs/bolt_pre.log 2>&1 || { echo "bolt pre failed"; exit 1; }
[ -n "${SKIP_PRE:-}" ] || { tail -2 logs/bolt_pre.log; $PY distill/bolt_act_calib.py --pre /media/big-disk-2/bolt/pre --bolt /media/big-disk-2/bolt/bf16 >> logs/bolt_pre.log 2>&1; }
$PY distill/gptq_mobile.py --base /media/big-disk-2/bolt/pre --dense /media/big-disk-2/bolt/bf16 --damp 0.001 --group 6 \
  --out /media/big-disk-2/bolt/mobile4-bolt > logs/bolt_gptq.log 2>&1 || { echo "bolt gptq failed"; exit 1; }
grep -E "val loss|wrote" logs/bolt_gptq.log
echo "BOLT BASE DONE"
