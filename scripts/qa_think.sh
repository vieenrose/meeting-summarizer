#!/usr/bin/env bash
# 2026-11-11 user: answerer thinking at max (xhigh) — rescore q38 RD MCQ to measure the answerer effect
cd ~/meeting-summarizer; export QA_THINK=1; R=reports/qa_think.txt
for P in msdev q12 ali20; do C=q38rd-$P
  python3 eval/qa_score_mcq.py data/qa_big_mcq/$P runs/student/$C reports/qa_big/$C.think.mcq.json --parallel 8 2>&1 | tail -n 1 | sed "s/^/THINK /" >> $R; done
echo "DONE $(date +%H:%M)" >> $R
