#!/usr/bin/env bash
# Judges seeds 9-12 as they are sampled (q38 on 8791, GPU1): MCQ then contradiction.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
R=reports/bolt_pool_s912.txt; J=reports/bolt_pool_s912_judge.txt
for S in 9 10 11 12; do for X in "moneyshow data/moneyshow/transcripts" "ivod data/v2/transcripts" "ivodL60k data/v2/transcripts_t60k" "alimeeting data/alimeeting/transcripts" "aishell4 data/aishell4/transcripts"; do read D TR <<< "$X"; C=pool-bolt4gbt5s$S-$D
  until grep -q "shape $C:" $R 2>/dev/null; do sleep 30; done
  QA_THINK=1 python3 eval/qa_score_mcq.py data/qa_salpool_mcq2/$D runs/student/$C reports/pool_mcq/$C.json --url http://127.0.0.1:8791/v1 --model q38 --parallel 6 > logs/rdb/mcq-$C.out 2>&1
  QA_THINK=1 python3 eval/mcq_fix_unparsed.py reports/pool_mcq/$C.json data/qa_salpool_mcq2/$D >> logs/rdb/mcq-$C.out 2>&1
  echo "$(date +%H:%M) $(grep -a '^mcq' logs/rdb/mcq-$C.out | tail -n 1 | cut -c1-220)" >> $J
  python3 eval/flatten_sections.py runs/student/$C runs/student/$C-flat > /dev/null 2>&1
  python3 eval/judge_prose_tx.py --candidate runs/student/$C-flat --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 6 --retrieve-uncited --split data/split_rdb_$D.json --transcripts $TR --out reports/pool_contr/$C.json > logs/rdb/contr-$C.out 2>&1
  echo "$(date +%H:%M) $(tail -n 1 logs/rdb/contr-$C.out | cut -c1-220)" >> $J
done; done
echo "BOLT POOL S912 JUDGE DONE $(date +%H:%M)" >> $J
