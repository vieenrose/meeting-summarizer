#!/usr/bin/env bash
# IFM K2-Horizon-0.9B (Llama-converted, runs/base/k2-llama) as a low-RAM student (user, 2026-10-07).
# Arm trad: v8strict rows as is. Arm simp: rows through OpenCC tw2s; the harness talks tw2s / reads back s2tw.
# Full FT data-parallel on both GPUs, best epoch by val loss -> Q8_0 GGUF, q12 at 4k, judged like E4B.
set -uo pipefail
cd /home/luigi/meeting-summarizer
R=reports/k2_horizon.txt
PY=~/.venvs/vllm/bin/python
BASE=${BASE:-$PWD/runs/base/k2-llama}
DEPLOY="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096"
ARMS=${ARMS:-"trad;v8strict;2e-5; simp;v8strict_s;2e-5;--opencc,tw2s:s2tw"}
gpu_free() { for p in $(pgrep -f '^/home/luigi/.venvs/cu13/bin/python -m vllm'); do kill $p; done
  until [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1) -lt 4000 ]; do sleep 5; done; }
judge_up() { curl -sf localhost:8700/v1/models >/dev/null && return 0
  nohup ~/.venvs/cu13/bin/python -m vllm.entrypoints.openai.api_server --model bahadirakdemir/gemma-4-31B-it-text-fp8 \
    --served-model-name judge --tensor-parallel-size 2 --max-model-len 24000 --gpu-memory-utilization 0.62 \
    --max-num-seqs 8 --port 8700 > logs/judge_dev.log 2>&1 &
  echo $! > logs/judge_dev.pid
  for _ in $(seq 60); do curl -sf localhost:8700/v1/models >/dev/null && return 0; kill -0 $! 2>/dev/null || return 1; sleep 15; done; return 1; }
echo "start $(date)" | tee -a $R
# train both arms first (judge down), then evaluate both
for arm in $(echo "$ARMS" | tr ' ' '\n' | grep .); do
  IFS=';' read -r tag rows lr extra <<< "$arm"
  out=runs/sft/k2-$tag; mkdir -p $out
  { [ -d $out/lora/epoch2 ] || [ -f $out/ft-q8_0.gguf ]; } && continue
  gpu_free
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -m torch.distributed.run --nproc_per_node 2 \
    --master_port 29572 distill/sft_agent.py --base $BASE --template k2-nothink --full --lr $lr --epochs 3 --accum 8 \
    --rows data/train/agent_sft_rows_$rows.jsonl --out $out/lora > logs/sft_k2-$tag.log 2>&1 \
    || echo "$tag sft failed" | tee -a $R
done
for arm in $(echo "$ARMS" | tr ' ' '\n' | grep .); do
  IFS=';' read -r tag rows lr extra <<< "$arm"; extra=${extra//,/ }
  out=runs/sft/k2-$tag
  { ls -d $out/lora/epoch* || [ -f $out/ft-q8_0.gguf ]; } >/dev/null 2>&1 || continue
  echo "== $tag ($rows, lr $lr)" | tee -a $R; grep -E "val loss" logs/sft_k2-$tag.log | tee -a $R
  best=$(grep -E "^epoch . val loss" logs/sft_k2-$tag.log | sort -k5 -n | head -1 | cut -d' ' -f2)
  echo "best epoch $best" | tee -a $R
  [ -f $out/ft-q8_0.gguf ] || $PY distill/merge_agent_lora.py --base $BASE --adapter $out/lora/epoch$best --quant Q8_0 \
    --converter scripts/convert_k2_gguf.py --out $out/ft-q8_0.gguf > logs/merge_k2-$tag.log 2>&1 \
    || { echo "$tag merge failed" | tee -a $R; continue; }
  judge_up || { echo "$tag judge failed to start" | tee -a $R; exit 1; }
  # 6144 per slot: windows are counted with the Qwen tokenizer, which K2's 64k vocab exceeds by ~25 % on zh
  env SERVER_ARGS="--skip-chat-parsing --chat-template-file $PWD/templates/k2_nothink.jinja" STUDENT_CTX=24576 \
    MODEL=$PWD/$out/ft-q8_0.gguf PREFIX=q12 SPLIT=data/split_rt_quick12.json \
    bash scripts/rt_dev.sh k2-$tag $DEPLOY ${extra:-} 2>&1 | tee -a $R
done
echo "K2 DONE $(date)" | tee -a $R
