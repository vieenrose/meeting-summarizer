#!/usr/bin/env bash
# 2026-11-12 the q38 RD summaries (q38rdA-pool-{D}) are training targets of arm mcq1m but never got contradiction verdicts (the own samples did).
# GPU1 q38 was idle → judge them (note: same model wrote and judges them, so this is a lower bound on their errors). Report reports/q38tgt_judge.txt
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
for X in "moneyshow moneyshow data/moneyshow/transcripts" "alimeeting alimeeting data/alimeeting/transcripts" "aishell4 aishell4 data/aishell4/transcripts" "ivod ivod data/v2/transcripts" "ivod ivodL data/v2/transcripts"; do read D SP TR <<< "$X"; C=q38rdA-pool-$D; O=reports/spark/q38rdA-pool-$SP-flat.json
  [ -s $O ] && continue; rm -rf runs/student/$C-flat; python3 eval/flatten_sections.py runs/student/$C runs/student/$C-flat > /dev/null 2>&1
  python3 eval/judge_prose_tx.py --candidate runs/student/$C-flat --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 6 --retrieve-uncited --split data/split_rdb_$SP.json --transcripts $TR --out $O 2>&1 | tail -n 1 | cut -c1-220 >> reports/q38tgt_judge.txt; done
echo "DONE $(date +%H:%M)" >> reports/q38tgt_judge.txt
