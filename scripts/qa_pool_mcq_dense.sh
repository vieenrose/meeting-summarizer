#!/usr/bin/env bash
# 2026-11-13 improvement (c): dense MCQ for the pool (all ~107 raw questions/meeting of data/qa_pool instead of the ~19 salient ones),
# to cut the question-draw noise of per-sample scores (memory pool-pair-labels-noisy). q38 on 8791, after the seed 9-12 judging.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
R=reports/qa_pool_mcq_dense.txt
for D in ivod moneyshow; do
  python3 eval/qa_mcq.py data/qa_pool/$D data/qa_pool_mcq/$D > logs/opus/qa_pool_mcq-$D.out 2>&1
  echo "$(date +%H:%M) $D $(tail -n 1 logs/opus/qa_pool_mcq-$D.out | cut -c1-300)" >> $R
done
echo "DENSE MCQ DONE $(date +%H:%M)" >> $R
