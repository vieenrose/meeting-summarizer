#!/usr/bin/env bash
# 2026-11-11 q38 contradiction verdicts of the pool candidates (constraint for the MCQ-reward rows): each seed is judged once its generation line is in reports/pool_cand.txt
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub; R=reports/pool_judge.txt
for s in 1 2 3 4 5 6 7 8; do for X in "moneyshow data/moneyshow/transcripts" "ivod data/v2/transcripts" "alimeeting data/alimeeting/transcripts" "aishell4 data/aishell4/transcripts"; do read D TR <<< "$X"; C=pool-rdsft1p1t9s$s-$D
  until grep -q "gen $C " reports/pool_cand.txt; do sleep 30; done
  rm -rf runs/student/$C-flat; python3 eval/flatten_sections.py runs/student/$C runs/student/$C-flat > /dev/null 2>&1
  python3 eval/judge_prose_tx.py --candidate runs/student/$C-flat --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 6 --retrieve-uncited --split data/split_rdb_$D.json --transcripts $TR --out reports/spark/$C-flat.json 2>&1 | tail -n 1 | cut -c1-260 >> $R
done; done; echo "POOLJUDGE DONE $(date +%H:%M)" >> $R
