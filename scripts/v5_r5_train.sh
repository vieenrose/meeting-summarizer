#!/usr/bin/env bash
# 2026-11-16 round 5 (docs/v5-round5-plan.md §5): one DPO arm on top of the MERGED model (bolt-bf16 + psent3n), recipe of psent3n
# (scripts/v5_sent3n.sh: lr 2e-5, rank 16, beta 0.1, NLL 0.2, label smoothing 0.1, 2 epochs, last checkpoint), then LoRA -> GGUF.
# The frozen DPO reference is therefore psent3n; the new LoRA is applied at inference on /media/big-disk-2/v5g0/g0m-q4km.gguf.
# Not to be started before the gates (G1, G2, G2b, G4), the integrated plan review and a quota reading.
# usage: scripts/v5_r5_train.sh ARM ROWS.jsonl [GPU=0] [EXTRA="--shuffle-labels" | "--seed 1" ...]
# then:  LORA=/home/luigi/models/v5-dpo-ARM/stepN/lora.gguf scripts/v5_dp_eval.sh ARM /media/big-disk-2/v5g0/g0m-q4km.gguf
cd ~/meeting-summarizer; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ARM=$1; ROWS=$2; GPU=${3:-0}; EXTRA=$4; H=/home/luigi/models/v5g0m/hf; O=/home/luigi/models/v5-dpo-$ARM; LL=$HOME/llama.cpp-lfm3; R=reports/v5_r5.txt
[ -f $H/model.safetensors ] && [ -s $ROWS ] || { echo "$ARM: missing base $H or rows $ROWS" >> $R; exit 1; }
[ -d $O ] && { echo "$ARM: $O exists, not overwritten" >> $R; exit 1; }
mkdir -p logs/v5dpo; echo "$(date +%H:%M) $ARM train start: rows $ROWS ($(wc -l < $ROWS)) gpu $GPU extra '$EXTRA'" >> $R
CUDA_VISIBLE_DEVICES=$GPU ~/.venvs/vllm/bin/python distill/dpo_long.py --base $H --rows $ROWS --out $O --epochs 2 --nll 0.2 --beta 0.1 --saves-per-epoch 1 $EXTRA 2>&1 | grep --line-buffered -v -e Warning -e "Loading weights" > logs/v5dpo/$ARM.log
AD=$(ls -d $O/step* 2>/dev/null | sort -V | tail -1); [ -n "$AD" ] || { echo "$ARM train failed (no checkpoint), see logs/v5dpo/$ARM.log" >> $R; exit 1; }
~/.venvs/vllm/bin/python $LL/convert_lora_to_gguf.py --base $H --outtype f16 --outfile $AD/lora.gguf $AD > logs/v5dpo/gguf_$ARM.log 2>&1 || { echo "$ARM gguf failed" >> $R; exit 1; }
echo "$(date +%H:%M) $ARM TRAIN DONE $AD/lora.gguf" >> $R
