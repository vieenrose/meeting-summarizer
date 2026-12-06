#!/usr/bin/env bash
# GRPO on E4B mobile from v1 (distill/grpo_mobile.py; reward design docs/grpo_reward.md). The policy and the
# judge do not fit on the GPUs together, so each round: rollout (2 GPUs) -> judge up, score -> judge down, train.
# Then the deployment chain + quick eval (13 sessions, 4k) on chosen rounds (scripts/eval_lora_q12.sh).
set -uo pipefail
cd /home/luigi/meeting-summarizer
PY=~/.venvs/vllm/bin/python
D=runs/grpo_e4b; mkdir -p $D
V1=runs/sft/mobile4/lora-v1s1/epoch0/qat_lora.safetensors
ROUNDS=${ROUNDS:-12}; N=${N:-96}; LR=${LR:-5e-6}
judge_up() {
  nohup ~/.venvs/cu13/bin/python -m vllm.entrypoints.openai.api_server --model bahadirakdemir/gemma-4-31B-it-text-fp8 \
    --served-model-name judge --tensor-parallel-size 2 --max-model-len 24000 --gpu-memory-utilization 0.62 \
    --max-num-seqs 16 --port 8700 > logs/judge_8700.log 2>&1 &
  until curl -sf localhost:8700/v1/models >/dev/null; do sleep 10; done
}
judge_down() {
  for p in $(pgrep -f '^/home/luigi/.venvs/cu13/bin/python -m vllm'); do kill $p; done
  until [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1) -lt 4000 ]; do sleep 5; done
}
judge_down
L=$V1
for k in $(seq 1 $ROUNDS); do
  R=$D/r$k
  [ -f $R/lora/qat_lora.safetensors ] && { L=$R/lora/qat_lora.safetensors; continue; }
  mkdir -p $R
  for s in 0 1; do
    CUDA_VISIBLE_DEVICES=$s $PY distill/grpo_mobile.py rollout --lora $L --offset $(( (k-1)*N )) --n $N --shard $s --shards 2 \
      --seed $k --out $R/roll$s.jsonl > logs/grpo_e4b_r${k}_roll$s.log 2>&1 &
    pids[$s]=$!
  done
  wait ${pids[0]} ${pids[1]} || { echo "r$k ROLLOUT FAILED"; exit 1; }
  judge_up
  echo "r$k $(python3 distill/grpo_mobile.py score --rollouts $R/roll0.jsonl,$R/roll1.jsonl --out $R/scored.jsonl 2>&1 | tail -1)"
  judge_down
  CUDA_VISIBLE_DEVICES=0,1 $PY -m torch.distributed.run --nproc_per_node 2 --master_port 29561 distill/grpo_mobile.py train \
    --lora $L --ref $V1 --scored $R/scored.jsonl --lr $LR --out $R/lora > logs/grpo_e4b_r${k}_train.log 2>&1 || { echo "r$k TRAIN FAILED"; exit 1; }
  echo "r$k $(grep -E '^train items' logs/grpo_e4b_r${k}_train.log) | $(grep -E '^ep ' logs/grpo_e4b_r${k}_train.log | tail -1)"
  L=$R/lora/qat_lora.safetensors
done
echo "GRPO ROUNDS DONE $(date)"
for k in ${EVAL_ROUNDS:-6 12}; do bash scripts/eval_lora_q12.sh grpo-r$k $D/r$k/lora/qat_lora.safetensors; done
echo "GRPO E4B DONE $(date)"
