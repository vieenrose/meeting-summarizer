#!/bin/bash
# ITN gate 2: q38 re-judge of ITN'd pbq s1 summaries, after svd5 judging frees q38.
cd ~/meeting-summarizer; R=reports/itn/rejudge.txt
until grep -q "SVD5 DONE" reports/s2/svd5.txt; do sleep 60; done
for d in msdev q12 ali20; do
  case $d in msdev) TR=data/moneyshow/transcripts; S=data/split_msdev.json;; q12) TR=data/v2/transcripts; S=data/split_rt_quick12.json;; ali20) TR=data/alimeeting/transcripts; S=data/split_ali20.json;; esac
  C=itn-pbq-n32k-$d-s1
  python3 eval/judge_prose_tx.py --candidate runs/student/$C --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --retrieve-uncited --split $S --transcripts $TR --out reports/v5_contr/$C.json 2>&1 | tail -1 >> $R
done; echo "ITN DONE $(date +%H:%M)" >> $R
