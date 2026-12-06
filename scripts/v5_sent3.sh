#!/usr/bin/env bash
# val = 12 held-out sessions (G1: acc > 0.75); then n32k dev eval 4 seeds + q38 contr. (G2).
cd ~/meeting-summarizer; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=/media/big-disk-2/bolt4gb/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf; LL=$HOME/llama.cpp-lfm3
arm=sent3; O=/home/luigi/models/v5-dpo-$arm
CUDA_VISIBLE_DEVICES=0 ~/.venvs/vllm/bin/python distill/dpo_long.py --base /home/luigi/models/bolt-bf16 --rows data/v5/sent_dpo_r3.jsonl --out $O --epochs 2 --nll 0 --beta 0.1 --saves-per-epoch 1 2>&1 | grep --line-buffered -v -e Warning -e "Loading weights" > logs/v5dpo/$arm.log
AD=$(ls -d $O/step* | sort -V | tail -1); G=$AD/lora.gguf
~/.venvs/vllm/bin/python $LL/convert_lora_to_gguf.py --base /home/luigi/models/bolt-bf16 --outtype f16 --outfile $G $AD > logs/v5dpo/gguf_$arm.log 2>&1 || { echo "$arm gguf failed" >> reports/v5_nsweep.txt; exit 1; }
scripts/v5_contr_watch2.sh p$arm > /dev/null 2>&1 &
LORA=$G scripts/v5_lora_eval.sh p$arm $M 32 "1 2 3 4" 8797 0
echo "V5 SENT3 DONE $(date +%H:%M)" >> reports/v5_nsweep.txt
