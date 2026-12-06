#!/usr/bin/env bash
# 2026-10-24: Ternary-Bonsai-2-2B (PQ2_0, PrismML fork, CPU only, -c 262144, KV q4_0) one-pass whole-transcript
# summary vs reading-agent S5 arms (E2B/E4B v1/OPD); long zh meetings first (MS-dev, q12), then ali20.
cd /home/luigi/meeting-summarizer; R=reports/bonsai2b_onepass.txt; T=$1; URL=$2
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
J="--judge-url http://127.0.0.1:8700/v1 --judge-model judge"
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
for S in "msdev data/split_msdev.json data/moneyshow/transcripts runs/v2/ms-gold-dev" \
         "q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000" \
         "ali20 data/split_ali20.json data/alimeeting/transcripts runs/v2/ali-gold"; do read P SP TR G <<< "$S"
  t=s5-$P-$T; log "== $t"
  python3 eval/onepass_summary.py --url $URL --split $SP --transcripts $TR --out runs/student/$t 2>&1 | tee -a $R
done
