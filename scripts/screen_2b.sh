#!/usr/bin/env bash
# edge-compat candidates (user, 2026-10-05: "lance Qwen3.5-2B & LFM2.5-2.6B après le DPO"): LoRA r32 on the
# v8strict rows, data-parallel on both GPUs, merged to Q4_0 GGUF, read at 4k on the 13 quick sessions,
# judged like E4B (Gemma-4-31B on :8700).
set -uo pipefail
cd /home/luigi/meeting-summarizer
until grep -qE "E4B DPO1 DONE|FAILED" reports/e4b_dpo1.txt 2>/dev/null; do sleep 60; done
R=reports/screen_2b.txt
PY=~/.venvs/vllm/bin/python
gpu_free() { kill $(cat logs/judge_dev.pid) 2>/dev/null; kill $(cat logs/dev_student.pid) 2>/dev/null
  pkill -f "served-model-name judge" 2>/dev/null
  until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)" -lt 2000 ]; do sleep 5; done; }
echo "start $(date)" | tee -a $R
SPECS=(
  "q35-2b;Qwen/Qwen3.5-2B;.*model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate|up|down)_proj);chatml-nothink"
  "lfm25-2.6b;LiquidAI/LFM2.5-2.6B;.*model\.layers\.\d+\.(self_attn\.(q|k|v|out)_proj|conv\.(in|out)_proj|feed_forward\.w[123]);auto"
)
DEPLOY="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096"
for spec in "${SPECS[@]}"; do
  IFS=';' read -r tag base targets tmpl <<< "$spec"
  out=runs/sft/$tag; mkdir -p $out
  gpu_free
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -m torch.distributed.run --nproc_per_node 2 distill/sft_agent.py \
    --base $base --targets "$targets" --template $tmpl --rank 32 --lr 2e-4 --epochs 2 --accum 4 \
    --rows data/train/agent_sft_rows_v8strict.jsonl --out $out/lora > logs/sft_$tag.log 2>&1 \
    || { echo "$tag sft failed" | tee -a $R; continue; }
  echo "== $tag" | tee -a $R; grep -E "val loss|trainable" logs/sft_$tag.log | tee -a $R
  CUDA_VISIBLE_DEVICES=0 $PY distill/merge_agent_lora.py --base $base --adapter $out/lora/epoch1 --out $out/ft-q4_0.gguf \
    > logs/merge_$tag.log 2>&1 || { echo "$tag merge failed" | tee -a $R; continue; }
  env SERVER_ARGS=--skip-chat-parsing STUDENT_CTX=16384 MODEL=$PWD/$out/ft-q4_0.gguf PREFIX=q12 SPLIT=data/split_rt_quick12.json \
    bash scripts/rt_dev.sh $tag-ft $DEPLOY 2>&1 | tee -a $R
done
echo "SCREEN 2B DONE $(date)" | tee -a $R
