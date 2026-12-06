#!/usr/bin/env bash
# 2026-11-12 follows bolt_pool_sample_par.sh: scores each finished sample set on the pool MCQ with q38 (GPU1, port 8791, QA_THINK=1).
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
R=reports/bolt_pool_score.txt; S=reports/bolt_pool_sample.txt
for D in moneyshow ivod ivodL alimeeting aishell4; do for N in 1 2 3 4; do C=pool-bolt4gbt5s$N-$D
  until grep -q "shape $C:" $S; do sleep 60; grep -q "server s$N died" $S && break; done
  QA_THINK=1 python3 eval/qa_score_mcq.py data/qa_salpool_mcq2/$D runs/student/$C reports/pool_mcq/$C.json --url http://127.0.0.1:8791/v1 --model q38 --parallel 6 > logs/rdb/score-$C.out 2>&1
  QA_THINK=1 python3 eval/mcq_fix_unparsed.py reports/pool_mcq/$C.json data/qa_salpool_mcq2/$D >> logs/rdb/score-$C.out 2>&1
  echo "$(date +%H:%M) $(grep '^mcq' logs/rdb/score-$C.out | tail -1 | cut -c1-240)" >> $R
done; done
echo "BOLT POOL SCORE DONE $(date +%H:%M)" >> $R
