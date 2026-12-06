#!/bin/bash
# Opus pool references -> one-anchor units -> q38 judge (support/contradiction). 2026-11-12
cd ~/meeting-summarizer
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
declare -A TR=([moneyshow]=data/moneyshow/transcripts [ivod]=data/v2/transcripts [ivodL60k]=data/v2/transcripts_t60k [alimeeting]=data/alimeeting/transcripts [aishell4]=data/aishell4/transcripts)
declare -A SP=([moneyshow]=data/split_rdb_moneyshow.json [ivod]=data/opus_ref/split_ivod76.json [ivodL60k]=data/split_rdb_ivodL60k.json [alimeeting]=data/split_rdb_alimeeting.json [aishell4]=data/split_rdb_aishell4.json)
for D in alimeeting aishell4 ivodL60k moneyshow ivod; do
  python3 distill/repair_targets.py units runs/student/opus55low-pool-$D runs/student/opus55full-pool-$D-units
  python3 eval/judge_prose_tx.py --candidate runs/student/opus55full-pool-$D-units --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --retrieve-uncited --split ${SP[$D]} --transcripts ${TR[$D]} --out reports/opus_test/contr-unitsfull-$D.json
done
echo UNITS FULL DONE
