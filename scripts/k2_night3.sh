#!/usr/bin/env bash
cd /home/luigi/meeting-summarizer
until grep -q "K2 H38 DONE" reports/k2_night.txt 2>/dev/null; do sleep 60; done
CKPT=$PWD/runs/sft/k2-cpt/lora/epoch1 GGUF=$PWD/runs/sft/k2-cpt/ft-q8_0.gguf T=k2-dpo-lr3 LR=3e-6 bash scripts/k2_dpo_round.sh
CKPT=$PWD/runs/sft/k2-cptdpo/lora/epoch0 GGUF=$PWD/runs/sft/k2-cptdpo/ft-q8_0.gguf T=k2-dpo2 bash scripts/k2_dpo_round.sh
echo "K2 NIGHT3 DONE $(date)" >> reports/k2_dpo_rounds.txt
