#!/usr/bin/env bash
# k2-tp2: k2-dpo-big + title/prose SFT with the agent-notes rows doubled (3115 rows, 1107 notes x2),
# because k2-tp (2008 rows) raised contradicted notes on h38 (15 % -> 22 %) while titles gained.
# Full FT on both GPUs (data-parallel), lr 5e-6, 1 epoch; then Q8_0 GGUF; q12 eval (notes, titles, prose).
set -uo pipefail
cd /home/luigi/meeting-summarizer
R=reports/k2_tp2.txt
PY=~/.venvs/vllm/bin/python
BASE=$PWD/runs/sft/k2-dpo-big/lora/epoch0
T=k2-tp2; out=runs/sft/$T
echo "start $(date)" | tee -a $R
# free both GPUs: the judge (vLLM) must stop during training
kill 1090670 2>/dev/null
until [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1) -lt 4000 ]; do sleep 5; done
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -m torch.distributed.run --nproc_per_node 2 --master_port 29581 \
  distill/sft_agent.py --base $BASE --template k2-nothink --full --lr 5e-6 --epochs 1 --accum 8 \
  --rows data/train/k2_tp2_mix.jsonl --out $out/lora > logs/sft_$T.log 2>&1 || { echo "sft failed" | tee -a $R; exit 1; }
grep -E "val loss" logs/sft_$T.log | tail -n 1 | tee -a $R
$PY distill/merge_agent_lora.py --base $BASE --adapter $out/lora/epoch0 --quant Q8_0 --converter scripts/convert_k2_gguf.py \
  --out $out/ft-q8_0.gguf --tmp $out/tmp > logs/gguf_$T.log 2>&1 || { echo "merge failed" | tee -a $R; exit 1; }
echo "gguf ok $(date)" | tee -a $R
# judge back up for scoring
CUDA_VISIBLE_DEVICES=0,1 nohup ~/.venvs/cu13/bin/python -m vllm.entrypoints.openai.api_server --model bahadirakdemir/gemma-4-31B-it-text-fp8 --served-model-name judge --tensor-parallel-size 2 --max-model-len 24000 --gpu-memory-utilization 0.62 --max-num-seqs 8 --port 8700 > logs/judge_vllm.log 2>&1 &
until curl -sf localhost:8700/v1/models >/dev/null; do sleep 10; done
DEPLOY="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096"
env SERVER_ARGS="--skip-chat-parsing --chat-template-file $PWD/templates/k2_nothink.jinja" STUDENT_CTX=24576 \
  MODEL=$PWD/$out/ft-q8_0.gguf PREFIX=q12 SPLIT=data/split_rt_quick12.json \
  bash scripts/rt_dev.sh $T $DEPLOY 2>&1 | tee -a $R
echo "K2 TP2 DONE $(date)" | tee -a $R
