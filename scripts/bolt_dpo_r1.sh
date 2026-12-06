#!/usr/bin/env bash
# 2026-11-13 Bolt DPO round 1: shuffled-label control (same setup as abdet), then the main run on all pairs (long IVOD included).
cd ~/meeting-summarizer; export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T="~/.venvs/vllm/bin/python distill/dpo_long.py --base /home/luigi/models/bolt-bf16 --epochs 3 --lr 2e-5"; O=/home/luigi/models/bolt-dpo
for a in det2 shuf2; do f=""; [ $a = shuf2 ] && f="--shuffle-labels"
  eval $T --rows data/bolt_pairs_s18.jsonl --out $O/ab_$a --max-prompt 20000 $f 2>&1 | grep --line-buffered -v -e Warning -e "Loading weights" > logs/bolt_ab_$a.log
  scripts/bolt_dpo_eval.sh ab$a $(ls -d $O/ab_$a/step* | sort -V | tail -1) "ali20 msdev" "1 2"
done
eval $T --rows data/bolt_pairs_s18.jsonl --out $O/r1_all 2>&1 | grep --line-buffered -v -e Warning -e "Loading weights" > logs/bolt_r1_all.log
L=$(ls -d $O/r1_all/step* | sort -V | tail -1)
scripts/bolt_dpo_eval.sh r1all $L "ali20 msdev q12" "1 2"
