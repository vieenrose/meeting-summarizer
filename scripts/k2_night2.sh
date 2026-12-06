#!/usr/bin/env bash
# K2 night queue 2: the 38-session held-out eval for K2 cpt and K2 cpt+DPO (13 sessions is ±4 pts).
cd /home/luigi/meeting-summarizer
R=reports/k2_night.txt
until grep -q "K2 NIGHT DONE" $R 2>/dev/null; do sleep 60; done
DEPLOY="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096"
for T in k2-cpt k2-cptdpo; do
  env SERVER_ARGS="--skip-chat-parsing --chat-template-file $PWD/templates/k2_nothink.jinja" STUDENT_CTX=24576 \
    MODEL=$PWD/runs/sft/$T/ft-q8_0.gguf PREFIX=h38 SPLIT=data/split_rt_heldout38.json \
    bash scripts/rt_dev.sh $T $DEPLOY 2>&1 | tail -9 | tee -a $R
done
echo "K2 H38 DONE $(date)" | tee -a $R
