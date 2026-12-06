#!/usr/bin/env bash
# 2026-11-15 rerun on bolt-q4deq (dequantized shipped Q4 = deployed weights); review A1 recipe (nll 0, ls 0, lr 5e-6).
# 2026-11-15 #76 rewrite-pair DPO (data/v5/pairs_rewrite32f.jsonl: q38-verified edits, no [mm:ss]/S\d+ changes, IVOD cap 80, weight 1/k).
# Review conditions: arm A rewrite (train seeds 1,2), arm B shuffle-labels control; eval n32k dev 4 seeds, q38 contr. on GPU1 (8791).
cd ~/meeting-summarizer; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=/media/big-disk-2/bolt4gb/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf; LL=$HOME/llama.cpp-lfm3; ROWS=data/v5/pairs_rewrite32f.jsonl
run() {  # arm seed extra-args
  arm=$1; O=/home/luigi/models/v5-dpo-$arm
  CUDA_VISIBLE_DEVICES=0 ~/.venvs/vllm/bin/python distill/dpo_long.py --base /home/luigi/models/bolt-q4deq --rows $ROWS --out $O \
    --epochs 1 --lr 5e-6 --beta 0.1 --nll 0 --label-smooth 0 --saves-per-epoch 2 --seed $2 $3 2>&1 \
    | grep --line-buffered -v -e Warning -e "Loading weights" > logs/v5dpo/$arm.log
  AD=$(ls -d $O/step* | sort -V | tail -1); G=$AD/lora.gguf
  ~/.venvs/vllm/bin/python $LL/convert_lora_to_gguf.py --base /home/luigi/models/bolt-q4deq --outtype f16 --outfile $G $AD > logs/v5dpo/gguf_$arm.log 2>&1 \
    || { echo "$arm gguf failed" >> reports/v5_nsweep.txt; return 1; }
  scripts/v5_contr_watch2.sh p$arm > /dev/null 2>&1 &
  LORA=$G scripts/v5_lora_eval.sh p$arm $M 32 "1 2 3 4" 8797 0
}
echo "$(date +%H:%M) q4deq dpo rows $(wc -l < $ROWS)" >> reports/v5_nsweep.txt
run qA1 1 ""
run qB1 1 "--shuffle-labels"
echo "V5 Q4DEQ DPO DONE $(date +%H:%M)" >> reports/v5_nsweep.txt
