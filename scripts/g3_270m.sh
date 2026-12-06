#!/usr/bin/env bash
# Gemma-3-270M-it as the 3rd low-RAM student (user, 2026-10-06): full fine-tune (fp32 master, bf16 autocast),
# data-parallel on both GPUs beside the judge, best epoch by val loss -> Q8_0 GGUF, read at 4k on the 13 quick
# sessions, judged like E4B (Gemma-4-31B on :8700). Arms: lr and data.
set -uo pipefail
cd /home/luigi/meeting-summarizer
R=reports/g3_270m.txt
PY=~/.venvs/vllm/bin/python
BASE=google/gemma-3-270m-it
DEPLOY="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096"
ARMS=${ARMS:-"a;v8strict;5e-5 b;v7all;5e-5 c;v8strict;1.5e-4"}
gpu_free() { for p in $(pgrep -f '^/home/luigi/.venvs/cu13/bin/python -m vllm'); do kill $p; done
  until [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1) -lt 4000 ]; do sleep 5; done; }
judge_up() { curl -sf localhost:8700/v1/models >/dev/null && return 0
  nohup ~/.venvs/cu13/bin/python -m vllm.entrypoints.openai.api_server --model bahadirakdemir/gemma-4-31B-it-text-fp8 \
    --served-model-name judge --tensor-parallel-size 2 --max-model-len 24000 --gpu-memory-utilization 0.62 \
    --max-num-seqs 8 --port 8700 > logs/judge_dev.log 2>&1 &
  echo $! > logs/judge_dev.pid
  for _ in $(seq 60); do curl -sf localhost:8700/v1/models >/dev/null && return 0; kill -0 $! 2>/dev/null || return 1; sleep 15; done; return 1; }
echo "start $(date)" | tee -a $R
for arm in $ARMS; do
  IFS=';' read -r tag rows lr extra <<< "$arm"; extra=${extra//,/ }
  out=runs/sft/g3-270m-$tag; mkdir -p $out
  [ -d $out/lora/epoch3 ] || gpu_free
  [ -d $out/lora/epoch3 ] || PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -m torch.distributed.run --nproc_per_node 2 \
    --master_port 29571 distill/sft_agent.py --base $BASE --full --lr $lr --epochs 4 --accum 8 \
    --rows data/train/agent_sft_rows_$rows.jsonl ${extra:-} --out $out/lora > logs/sft_g3-270m-$tag.log 2>&1 \
    || { echo "$tag sft failed" | tee -a $R; continue; }
  echo "== $tag ($rows, lr $lr)" | tee -a $R; grep -E "val loss" logs/sft_g3-270m-$tag.log | tee -a $R
  best=$(grep -E "^epoch . val loss" logs/sft_g3-270m-$tag.log | sort -k5 -n | head -1 | cut -d' ' -f2)
  echo "best epoch $best" | tee -a $R
  $PY distill/merge_agent_lora.py --base $BASE --adapter $out/lora/epoch$best --quant Q8_0 --out $out/ft-q8_0.gguf \
    > logs/merge_g3-270m-$tag.log 2>&1 || { echo "$tag merge failed" | tee -a $R; continue; }
  judge_up || { echo "$tag judge failed to start" | tee -a $R; exit 1; }
  env SERVER_ARGS=--skip-chat-parsing STUDENT_CTX=16384 MODEL=$PWD/$out/ft-q8_0.gguf PREFIX=q12 SPLIT=data/split_rt_quick12.json \
    bash scripts/rt_dev.sh g3-270m-$tag $DEPLOY 2>&1 | tee -a $R
done
echo "G3 270M DONE $(date)" | tee -a $R
