#!/usr/bin/env bash
# 2026-11-11 salient questionnaire for the TRAINING pool (reward for Spark FT): Go deepseek high writes 20 q/meeting, q38 (GPU1) converts to MCQ,
# refill of guessable items, traps (qa_trap.py). Output data/qa_salpool_mcq2/{D}
cd ~/meeting-summarizer; export QA_GEN_EFFORT=high; R=reports/qa_sal_pool.txt
for s in moneyshow:data/moneyshow/transcripts ivod:data/v2/transcripts alimeeting:data/alimeeting/transcripts aishell4:data/aishell4/transcripts; do IFS=: read D TR <<< "$s"
  python3 eval/qa_build_sal.py data/split_rdb_$D.json $TR data/qa_salpool/$D --per 20 --slices 3 --url go --model deepseek-v4.1-flash --parallel 8 2>&1 | tail -n 1 | cut -c1-400 >> $R
  python3 eval/qa_mcq.py data/qa_salpool/$D data/qa_salpool_mcq/$D 2>&1 | tail -n 1 | cut -c1-400 >> $R
  python3 eval/qa_mcq_refill.py data/qa_salpool/$D data/qa_salpool_mcq/$D data/qa_salpool_mcq2/$D 2>&1 | tail -n 1 | cut -c1-400 >> $R
  python3 eval/qa_trap.py data/qa_salpool_mcq2/$D $TR 2>&1 | tail -n 1 | cut -c1-400 >> $R
done; echo "SALPOOL DONE $(date +%H:%M)" >> $R
