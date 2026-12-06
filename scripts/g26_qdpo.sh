#!/bin/bash
# QLoRA (Unsloth 4-bit, attention-only LoRA) DPO on edit-plan pairs, data-parallel on 2 GPUs
cd ~/meeting-summarizer
CUDA_VISIBLE_DEVICES=0,1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ~/.venvs/vllm/bin/python -m torch.distributed.run --nproc_per_node 2 \
  distill/dpo_hf.py --unsloth --base /media/big-disk-2/g26/bf16 --rows data/train/ep_dpo_g26.jsonl --out /media/big-disk-2/g26/qdpo1 \
  > logs/g26_qdpo1.log 2>&1; rc=$?
echo "$(TZ=Asia/Taipei date +%m-%d\ %H:%M) g26 QLoRA DPO exit $rc $(grep 'val margin' logs/g26_qdpo1.log | tail -1)" >> reports/g26.txt
