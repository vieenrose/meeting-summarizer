#!/usr/bin/env bash
# 2026-11-04 (user approved): Haiku judge_prose_tx on dev2 (seed 2, T0.7) prose500 outputs, dpozs1 vs zero-shot Q4_0.
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub; R=reports/dev_judge/README2.txt
for M in dpozs1 zs; do
for S in "msdev data/split_msdev.json data/moneyshow/transcripts" "ali20 data/split_ali20.json data/alimeeting/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts"; do read P SP TR <<< "$S"
  python3 eval/judge_prose_tx.py --candidate runs/student/dev2-$M-$P --judge-url haiku --judge-model haiku --parallel 4 --split $SP --transcripts $TR --out reports/dev_judge/tx2_$M-$P.json 2>&1 | tail -1 >> $R
done; done
echo "$(date +%m-%d\ %H:%M) DEV JUDGE DONE" >> $R
