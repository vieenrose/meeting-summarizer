#!/usr/bin/env bash
# LiteRT-LM GPU (fp32 activations) quality on IVOD 38: v11 blockwise-32 export vs mobile + GPTQ v6.
set -uo pipefail
cd /home/luigi/meeting-summarizer
bash scripts/lt_eval.sh v11b32f32-litert "v11b32f32,gpu,8192" > logs/lt_eval_v11b32f32.log 2>&1 &
A=$!
SKIP_JUDGE=1 bash scripts/lt_eval.sh mgptqd1-litert "mgptqd1f32,gpu,8192" > logs/lt_eval_mgptqd1.log 2>&1
wait $A
echo "LT NIGHT DONE $(date)"
