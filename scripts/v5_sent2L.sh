#!/usr/bin/env bash
# 2026-11-14 round 4 psent2-L: sent_dpo_r2 + stop pairs (distill/v5_stop_pairs.py), NLL off, GPU0; eval n32k 4 seeds; q38 contr. on GPU1.
cd ~/meeting-summarizer; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=/media/big-disk-2/bolt4gb/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf; LL=$HOME/llama.cpp-lfm3
P=$(cat logs/v5dpo/stop_pairs.pid); while kill -0 $P 2>/dev/null; do sleep 30; done
kill $(cat logs/v5dpo/srv_stoppairs.pid); sleep 10
cat data/v5/sent_dpo_r2.jsonl data/v5/stop_pairs.jsonl > data/v5/sent_dpo_r4L.jsonl
echo "$(date +%H:%M) psent2L rows $(wc -l < data/v5/sent_dpo_r4L.jsonl) ($(tail -1 logs/v5dpo/stop_pairs.log))" >> reports/v5_nsweep.txt
arm=sent2L; O=/home/luigi/models/v5-dpo-$arm
CUDA_VISIBLE_DEVICES=0 ~/.venvs/vllm/bin/python distill/dpo_long.py --base /home/luigi/models/bolt-bf16 --rows data/v5/sent_dpo_r4L.jsonl --out $O --epochs 2 --nll 0 --beta 0.1 --saves-per-epoch 1 2>&1 | grep --line-buffered -v -e Warning -e "Loading weights" > logs/v5dpo/$arm.log
AD=$(ls -d $O/step* | sort -V | tail -1); G=$AD/lora.gguf
~/.venvs/vllm/bin/python $LL/convert_lora_to_gguf.py --base /home/luigi/models/bolt-bf16 --outtype f16 --outfile $G $AD > logs/v5dpo/gguf_$arm.log 2>&1 || { echo "$arm gguf failed" >> reports/v5_nsweep.txt; exit 1; }
scripts/v5_contr_watch2.sh p$arm > /dev/null 2>&1 &
LORA=$G scripts/v5_lora_eval.sh p$arm $M 32 "1 2 3 4" 8797 0
echo "V5 SENT2L DONE $(date +%H:%M)" >> reports/v5_nsweep.txt
