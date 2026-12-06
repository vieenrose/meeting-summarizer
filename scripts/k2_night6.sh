#!/bin/bash
cd ~/meeting-summarizer
CKPT=$PWD/runs/sft/k2-cpt/lora/epoch1 GGUF=$PWD/runs/sft/k2-cpt/ft-q8_0.gguf T=k2-dpo-xl LR=3e-6 \
  ONP_SPLIT=data/split_onpolicy_ali.json TX=data/alimeeting/transcripts \
  PAIRS_EXTRA=data/train/agent_dpo_pairs_k2-dpo-big.comb.jsonl bash scripts/k2_dpo_round.sh
grep -q "ROUND DONE k2-dpo-xl" reports/k2_dpo_rounds.txt || { echo "NIGHT6 FAILED" >> reports/k2_dpo_rounds.txt; exit 1; }
DEPLOY="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096"
ev() { env SERVER_ARGS="--skip-chat-parsing --chat-template-file $PWD/templates/k2_nothink.jinja" STUDENT_CTX=24576 \
  MODEL=$PWD/runs/sft/$1/ft-q8_0.gguf "${@:2}" bash scripts/rt_dev.sh $1 $DEPLOY 2>&1 | tail -3 | tee -a reports/k2_dpo_rounds.txt; }
ev k2-dpo-xl PREFIX=h38 SPLIT=data/split_rt_heldout38.json
python3 eval/minutes_report.py --run h38-k2-dpo-xl --gold runs/v2/w4000 | tail -1 | tee -a reports/k2_dpo_rounds.txt
for t in k2-dpo-xl k2-dpo-big k2-cpt; do
  ev $t PREFIX=ali SPLIT=data/split_ali20.json TRANSCRIPTS=data/alimeeting/transcripts GOLD=runs/v2/ali-gold
done
echo "K2 NIGHT6 DONE $(date)" >> reports/k2_dpo_rounds.txt
