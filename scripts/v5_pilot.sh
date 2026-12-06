#!/usr/bin/env bash
# 2026-11-13 v5 step 4 pilot (reviewer go): DPO+NLL 0.2, beta 0.1, 1 epoch, 3 domains; arms repair vs removal-only; n32k dev eval 4 seeds + q38 contr.
cd ~/meeting-summarizer; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=/media/big-disk-2/bolt4gb/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf; LL=$HOME/llama.cpp-lfm3
for arm in repair removal; do O=/home/luigi/models/v5-dpo-$arm
  CUDA_VISIBLE_DEVICES=0 ~/.venvs/vllm/bin/python distill/dpo_long.py --base /home/luigi/models/bolt-bf16 --rows data/v5/pilot_$arm.jsonl --out $O --epochs 1 --nll 0.2 --beta 0.1 --saves-per-epoch 1 2>&1 | grep --line-buffered -v -e Warning -e "Loading weights" > logs/v5dpo/$arm.log
  AD=$(ls -d $O/step* | sort -V | tail -1); G=$AD/lora.gguf
  ~/.venvs/vllm/bin/python $LL/convert_lora_to_gguf.py --base /home/luigi/models/bolt-bf16 --outtype f16 --outfile $G $AD > logs/v5dpo/gguf_$arm.log 2>&1 || { echo "$arm gguf failed" >> reports/v5_nsweep.txt; continue; }
  scripts/v5_contr_watch2.sh p$arm > /dev/null 2>&1 &
  LORA=$G scripts/v5_lora_eval.sh p$arm $M 32 "1 2 3 4" 8797 0
done
echo "V5 PILOT DONE $(date +%H:%M)" >> reports/v5_nsweep.txt
