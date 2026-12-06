#!/usr/bin/env bash
# K2 0.9B text-only int8 QAT (LiteRT q8 grid, self-KD from the float copy) from the best title/notes checkpoint,
# then Q8_0 GGUF and h38 eval (notes/minutes, titles, prose) against the E2B mobile FT baseline:
#   titles mean >= 4.05, minutes contradicted <= 17 % (unsup <= 5 %, cov >= 0.92), prose supported >= 86.6 %.
# usage: scripts/k2_q8.sh <base-lora-epoch-dir> <tag> [rows]
set -uo pipefail
cd /home/luigi/meeting-summarizer
BASE=$1; T=$2; ROWS=${3:-data/train/agent_sft_rows_v8strict.jsonl}; R=reports/k2_q8.txt
PY=~/.venvs/vllm/bin/python; out=runs/sft/$T
echo "== $T from $BASE $(date)" | tee -a $R
[ -d $out/lora/epoch0 ] || PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -m torch.distributed.run --nproc_per_node 2 \
  --master_port 29591 distill/sft_agent.py --base $BASE --template k2-nothink --full --qat8 --self-kd --kd-weight 0.8 \
  --lr ${LR:-2e-6} ${EXTRA:-} --epochs 1 --accum 8 --rows $ROWS --out $out/lora \
  > logs/sft_$T.log 2>&1 || { echo "qat8 failed" | tee -a $R; exit 1; }
grep -E "val loss" logs/sft_$T.log | tail -n 1 | tee -a $R
$PY distill/merge_agent_lora.py --base $BASE --adapter $out/lora/epoch0 --quant Q8_0 --converter scripts/convert_k2_gguf.py \
  --out $out/ft-q8_0.gguf --tmp $out/tmp > logs/gguf_$T.log 2>&1 || { echo "merge failed" | tee -a $R; exit 1; }
echo "gguf ok $(date)" | tee -a $R
