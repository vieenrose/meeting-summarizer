#!/usr/bin/env bash
# More on-policy pairs: K2 cpt reads the other 123 IVOD training sessions; DPO lr 3e-6 on those + the first 518.
cd /home/luigi/meeting-summarizer
until grep -q "K2 NIGHT4 DONE" reports/k2_dpo_rounds.txt 2>/dev/null; do sleep 60; done
CKPT=$PWD/runs/sft/k2-cpt/lora/epoch1 GGUF=$PWD/runs/sft/k2-cpt/ft-q8_0.gguf T=k2-dpo-big LR=3e-6 \
  ONP_SPLIT=data/split_onpolicy_more.json PAIRS_EXTRA=data/train/agent_dpo_pairs_onp_k2_fixonly.jsonl bash scripts/k2_dpo_round.sh
DEPLOY="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096"
T=k2-dpo-big
env SERVER_ARGS="--skip-chat-parsing --chat-template-file $PWD/templates/k2_nothink.jinja" STUDENT_CTX=24576 \
  MODEL=$PWD/runs/sft/$T/ft-q8_0.gguf PREFIX=h38 SPLIT=data/split_rt_heldout38.json \
  bash scripts/rt_dev.sh $T $DEPLOY 2>&1 | tail -3 | tee -a reports/k2_dpo_rounds.txt
python3 eval/minutes_report.py --run h38-$T --gold runs/v2/w4000 | tail -1 | tee -a reports/k2_dpo_rounds.txt
echo "K2 NIGHT5 DONE $(date)" >> reports/k2_dpo_rounds.txt
