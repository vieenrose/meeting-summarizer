#!/usr/bin/env bash
# 2026-11-03: Haiku judge_prose_tx on the AISHELL-4 samples (after chain3 generation).
cd /home/luigi/meeting-summarizer; R=reports/lfm3_p500_select.txt
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
until grep -q "C3 GEN DONE" logs/lfm3_p500_chain3.log; do sleep 30; done
pkill -f ninfer-serve
for T in a4a a4b; do for S in "" -s1 -s2; do
  python3 eval/judge_prose_tx.py --candidate runs/teacher/q38-p500-train-$T$S --judge-url haiku --judge-model haiku --parallel 12 \
    --split data/split_a4train_${T:2}.json --transcripts data/aishell4/transcripts --out reports/p500sel/tx_$T$S.json 2>&1 | tail -1 | tee -a $R
done; done
echo "$(date +%m-%d\ %H:%M) A4 JUDGE DONE" | tee -a $R
