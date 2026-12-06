#!/usr/bin/env bash
# 2026-11-13 v5 sentence-level DPO (reviewer plan after G0 PASS 70 %): rows from v5_sent_pairs.py, DPO on sentence tokens only, no NLL;
# val = 12 held-out sessions (G1: acc > 0.75); then n32k dev eval 4 seeds + q38 contr. (G2).
cd ~/meeting-summarizer; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=/media/big-disk-2/bolt4gb/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf; LL=$HOME/llama.cpp-lfm3
until grep -q G0DONE logs/v5dpo/sentpairs.log; do sleep 60; done
python3 distill/v5_sent_pairs.py data/v5/sent_pairs_all.jsonl data/v5/sent_dpo.jsonl >> reports/v5_nsweep.txt
arm=sent; O=/home/luigi/models/v5-dpo-$arm
CUDA_VISIBLE_DEVICES=0 ~/.venvs/vllm/bin/python distill/dpo_long.py --base /home/luigi/models/bolt-bf16 --rows data/v5/sent_dpo.jsonl --out $O --epochs 2 --nll 0 --beta 0.1 --saves-per-epoch 1 2>&1 | grep --line-buffered -v -e Warning -e "Loading weights" > logs/v5dpo/$arm.log
AD=$(ls -d $O/step* | sort -V | tail -1); G=$AD/lora.gguf
~/.venvs/vllm/bin/python $LL/convert_lora_to_gguf.py --base /home/luigi/models/bolt-bf16 --outtype f16 --outfile $G $AD > logs/v5dpo/gguf_$arm.log 2>&1 || { echo "$arm gguf failed" >> reports/v5_nsweep.txt; exit 1; }
scripts/v5_contr_watch2.sh p$arm > /dev/null 2>&1 &
LORA=$G scripts/v5_lora_eval.sh p$arm $M 32 "1 2 3 4" 8797 0
echo "V5 SENT DONE $(date +%H:%M)" >> reports/v5_nsweep.txt
