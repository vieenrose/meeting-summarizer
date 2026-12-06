#!/bin/bash
# 2026-11-16 ITN gate 2, rerun: itn_rejudge.sh lacked the stub PYTHONPATH (ModuleNotFoundError asr_streaming). q38 re-judge of ITN'd pbq s1 summaries.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub; R=reports/itn/rejudge.txt
for d in msdev q12 ali20; do
  case $d in msdev) TR=data/moneyshow/transcripts; S=data/split_msdev.json;; q12) TR=data/v2/transcripts; S=data/split_rt_quick12.json;; ali20) TR=data/alimeeting/transcripts; S=data/split_ali20.json;; esac
  C=itn-pbq-n32k-$d-s1
  python3 eval/judge_prose_tx.py --candidate runs/student/$C --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --retrieve-uncited --split $S --transcripts $TR --out reports/v5_contr/$C.json 2>&1 | tail -1 >> $R
done; echo "ITN2 DONE $(date +%H:%M)" >> $R
