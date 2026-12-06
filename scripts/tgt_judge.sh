#!/usr/bin/env bash
# 2026-11-11 verify targets: q38 contradiction judge per sentence on Go and q38 targets (pool).
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub; R=reports/tgt_judge.txt
for X in tgt tgtq; do for s in moneyshow:data/moneyshow/transcripts ivod:data/v2/transcripts alimeeting:data/alimeeting/transcripts aishell4:data/aishell4/transcripts; do IFS=: read D TR <<< "$s"; C=$X-$D
  rm -rf runs/student/$C-flat; python3 eval/flatten_sections.py runs/$X/$D runs/student/$C-flat
  python3 eval/judge_prose_tx.py --candidate runs/student/$C-flat --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 16 --retrieve-uncited --split data/split_rdb_$D.json --transcripts $TR --out reports/spark/q38_$C.json 2>&1 | tail -n 1 | sed "s/^/$C /" >> $R
done; done; echo "JUDGE DONE $(date +%H:%M)" >> $R
