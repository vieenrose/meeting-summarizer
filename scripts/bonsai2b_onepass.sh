#!/usr/bin/env bash
# 2026-10-24: Ternary-Bonsai-2-2B (PQ2_0, PrismML fork, CPU only, -c 262144, KV q4_0) one-pass whole-transcript
# summary vs reading-agent S5 arms (E2B/E4B v1/OPD); long zh meetings first (MS-dev, q12), then ali20.
cd /home/luigi/meeting-summarizer; R=reports/bonsai2b_onepass.txt
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
J="--judge-url http://127.0.0.1:8700/v1 --judge-model judge"; T=bonsai2b1p; URL=http://127.0.0.1:8160/v1
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
for S in "msdev data/split_msdev.json data/moneyshow/transcripts runs/v2/ms-gold-dev" \
         "q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000" \
         "ali20 data/split_ali20.json data/alimeeting/transcripts runs/v2/ali-gold"; do read P SP TR G <<< "$S"
  t=s5-$P-$T; log "== $t"
  python3 eval/onepass_summary.py --url $URL --split $SP --transcripts $TR --out runs/student/$t 2>&1 | tee -a $R
  python3 eval/judge_prose.py --units --candidate runs/student/$t $J --split $SP --gold $G --out reports/judge_prose_$t.json 2>&1 | tail -1 | tee -a $R
  python3 eval/judge_prose_tx.py --candidate runs/student/$t $J --split $SP --transcripts $TR --out reports/judge_prose_tx_$t.json 2>&1 | tail -1 | tee -a $R
  for B in e2bv1 e2bOPD e4bv1 e4bOPD; do [ -f reports/judge_prose_s5-$P-$B.json ] && { echo "vs $B" | tee -a $R
    python3 eval/paired_bootstrap.py --a reports/judge_prose_s5-$P-$B.json --b reports/judge_prose_$t.json 2>&1 | tail -3 | tee -a $R; }; done
done
log "ONEPASS DONE"
