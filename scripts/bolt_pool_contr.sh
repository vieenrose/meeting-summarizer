#!/usr/bin/env bash
# 2026-11-12 follows bolt_pool_sample_par.sh: q38 contradiction judge (GPU1, port 8791) on each finished Bolt pool sample set,
# for pair mining (fidelity is Bolt's first defect: 28 % contradicted on MS-dev). MCQ scoring runs in parallel (bolt_pool_score.sh).
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
R=reports/bolt_pool_contr.txt; S=reports/bolt_pool_sample.txt; mkdir -p reports/pool_contr
for X in "moneyshow data/moneyshow/transcripts" "ivod data/v2/transcripts" "ivodL data/v2/transcripts" "alimeeting data/alimeeting/transcripts" "aishell4 data/aishell4/transcripts"; do read D TR <<< "$X"; for N in 1 2 3 4; do C=pool-bolt4gbt5s$N-$D
  until grep -q "shape $C:" $S; do sleep 60; grep -q "server s$N died" $S && break; done
  python3 eval/flatten_sections.py runs/student/$C runs/student/$C-flat > /dev/null 2>&1
  python3 eval/judge_prose_tx.py --candidate runs/student/$C-flat --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 6 --retrieve-uncited --split data/split_rdb_$D.json --transcripts $TR --out reports/pool_contr/$C.json > logs/rdb/contr-$C.out 2>&1
  echo "$(date +%H:%M) $(tail -n 1 logs/rdb/contr-$C.out | cut -c1-240)" >> $R
done; done
echo "BOLT POOL CONTR DONE $(date +%H:%M)" >> $R
