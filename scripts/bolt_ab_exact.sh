#!/bin/bash
# 2026-11-12 review condition (b): detached-prefix vs exact backprop, same pairs (prompt <= 20k tokens), same seed.
cd ~/meeting-summarizer
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for arm in det exact; do
  f=""; [ $arm = exact ] && f="--exact"
  ~/.venvs/vllm/bin/python distill/dpo_long.py --base /home/luigi/models/bolt-bf16 --rows data/bolt_pairs_s18.jsonl \
    --out /home/luigi/models/bolt-dpo/ab_$arm --max-prompt 20000 --epochs 3 --lr 2e-5 $f 2>&1 | grep --line-buffered -v -e Warning -e "Loading weights" > logs/bolt_ab_$arm.log
done
