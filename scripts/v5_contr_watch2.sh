#!/usr/bin/env bash
# 2026-11-13 q38 contradiction (GPU1, port 8791) on each merged v5 sweep run as soon as the sweep has merged it.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
TAG=$1; R=reports/v5_nsweep_contr.txt; mkdir -p reports/v5_contr
while :; do
  for C in $(grep -o "shape $TAG-n[0-9]*k-[a-z0-9]*-s[0-9]*" reports/v5_nsweep.txt | cut -d' ' -f2); do
    O=reports/v5_contr/$C.json; [ -f $O ] && continue
    case $C in *-mslong-*|*-alilong-*|*-ivlong-*) x=${C%-s*}; SP=data/v5long/split_${x##*-}.json; TR=data/v5long/transcripts;; *msdev3*) SP=data/v5cat/split_msdev3.json; TR=data/v5cat/transcripts;; *msdev*) SP=data/split_msdev.json; TR=data/moneyshow/transcripts;; *q12*) SP=data/split_rt_quick12.json; TR=data/v2/transcripts;; *ali20*) SP=data/split_ali20.json; TR=data/alimeeting/transcripts;; esac
    python3 eval/judge_prose_tx.py --candidate runs/student/$C --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --retrieve-uncited --split $SP --transcripts $TR --out $O 2>&1 | tail -1 >> $R
  done
  grep -q "$TAG NSWEEP DONE" reports/v5_nsweep.txt && [ -z "$(for C in $(grep -o "shape $TAG-n[0-9]*k-[a-z0-9]*-s[0-9]*" reports/v5_nsweep.txt | cut -d' ' -f2); do [ -f reports/v5_contr/$C.json ] || echo x; done)" ] && break
  sleep 120
done; echo "CONTR WATCH DONE" >> $R
