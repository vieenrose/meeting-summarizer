#!/usr/bin/env bash
# 2026-11-06 continuation of lfm3_s2k_masked.sh after its parent was stopped, to free GPU1 for Dory: the running judge loops finish, then repair + re-judge run on GPU0 only.
# Usage: lfm3_s2k_masked_g0.sh <pid of GPU0 judge loop> <pid of GPU0 q38 server>
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
R=reports/lfm3_s2k_masked.txt; O=reports/onpol_s2k1; LOOP0=$1; Q0=$2; ALL="ms ali a4a syn0 a4b ivod syn1"
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
declare -A SP=([ms]=data/split_1ptrain_ms.json [ali]=data/split_1ptrain_ali.json [a4a]=data/split_a4train_a.json [a4b]=data/split_a4train_b.json [ivod]=data/split_1ptrain_ivod.json [syn0]=data/split_s2kmask_0.json [syn1]=data/split_s2kmask_1.json)
declare -A TX=([ms]=data/moneyshow/transcripts [ali]=data/alimeeting/transcripts [a4a]=data/aishell4/transcripts [a4b]=data/aishell4/transcripts [ivod]=data/v2/transcripts [syn0]=data/synth_train/tx_all [syn1]=data/synth_train/tx_all)
while kill -0 $LOOP0 2>/dev/null; do sleep 20; done
for d in $ALL; do [ -s $O/tx_$d-s1.json ] || { log "judge failed: $d"; kill $Q0; exit 1; }; done; log "JUDGE DONE"
python3 distill/repair_drafts.py --url http://127.0.0.1:8660/v1 --tag s2k1 --doms $ALL --parallel 8 >> $R 2>&1 || { log "repair failed"; kill $Q0; exit 1; }; log "REPAIR DONE"
for d in $ALL; do
  python3 eval/judge_prose_tx.py --candidate runs/student/rep-s2k1-$d-s1 --judge-url http://127.0.0.1:8660/v1 --judge-model q38 --parallel 8 --retrieve-uncited --split ${SP[$d]} --transcripts ${TX[$d]} --out $O/rep_$d-s1.json 2>&1 | tail -n 1 >> $R
  [ ${PIPESTATUS[0]} = 0 ] || { log "rejudge failed: $d"; kill $Q0; exit 1; }
done
kill $Q0
python3 distill/masked_pairs.py data/masked_s2k1.jsonl --tag s2k1 --seeds s1 >> $R 2>&1
log "S2KM PAIRS DONE"
