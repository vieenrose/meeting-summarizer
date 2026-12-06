#!/bin/bash
# 2026-11-12 MCQ of Bolt 4GB zero-shot seeds 2-4 (seed noise + best-of-4 headroom), judge q38 on GPU1
cd ~/meeting-summarizer; R=reports/bolt_seeds.txt
for d in msdev q12 ali20; do for s in 2 3 4; do C=bolt4gb-$d-s$s; O=reports/dev_q38judge/$C.json
  [ -s $O ] || QA_THINK=1 python3 eval/qa_score_mcq.py data/qa_s40_cal/$d runs/student/$C $O --url http://127.0.0.1:8791/v1 --model q38 --parallel 6 >> $R 2>&1
  python3 eval/mcq_fix_unparsed.py $O data/qa_s40_cal/$d >> $R 2>&1
done; done
echo "SEEDS DONE $(date +%H:%M)" >> $R
