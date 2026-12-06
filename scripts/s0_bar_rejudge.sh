#!/usr/bin/env bash
# 2026-11-16 S0: re-judge mobile-v2 (s5-*-e4bOPD) with the same q38 judge/settings as Bolt v5 (v5_contr_watch2.sh).
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
R=reports/s0_bar.txt
for C in s5-ali20-e4bOPD s5-msdev-e4bOPD s5-q12-e4bOPD; do
  case $C in *msdev*) SP=data/split_msdev.json; TR=data/moneyshow/transcripts;; *q12*) SP=data/split_rt_quick12.json; TR=data/v2/transcripts;; *ali20*) SP=data/split_ali20.json; TR=data/alimeeting/transcripts;; esac
  python3 eval/judge_prose_tx.py --candidate runs/student/$C --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --retrieve-uncited --split $SP --transcripts $TR --out reports/v5_contr/q38-$C.json 2>&1 | tail -1 >> $R
done; echo "S0 DONE $(date +%H:%M)" >> $R
