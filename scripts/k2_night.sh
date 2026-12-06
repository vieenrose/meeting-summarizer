#!/usr/bin/env bash
# K2 night queue: after the DPO eval, harness variants on the K2 cpt SFT (window size).
cd /home/luigi/meeting-summarizer
R=reports/k2_night.txt
until grep -q "K2 DPO DONE" reports/k2_dpo.txt 2>/dev/null || grep -qE "^(dpo|merge|pairs) failed" reports/k2_dpo.txt 2>/dev/null; do sleep 60; done
echo "start $(date)" | tee -a $R
for W in 1000; do
  DEPLOY="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens $W --restart-journal-tokens 1200 --ctx 4096"
  env SERVER_ARGS="--skip-chat-parsing --chat-template-file $PWD/templates/k2_nothink.jinja" STUDENT_CTX=24576 \
    MODEL=$PWD/runs/sft/k2-cpt/ft-q8_0.gguf PREFIX=q12 SPLIT=data/split_rt_quick12.json \
    bash scripts/rt_dev.sh k2-cpt-w$W $DEPLOY 2>&1 | tee -a $R
done
echo "K2 NIGHT DONE $(date)" | tee -a $R
