#!/usr/bin/env bash
# 2026-11-02 one-pass teacher screen: Claude Haiku low effort (claude CLI) on the 3 dev domains.
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
cd /home/luigi/meeting-summarizer; R=reports/bonsai2b_onepass.txt
for S in "msdev data/split_msdev.json data/moneyshow/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts" \
         "ali20 data/split_ali20.json data/alimeeting/transcripts"; do read P SP TR <<< "$S"
  echo "== s5-$P-haiku1p" >> $R
  python3 eval/onepass_summary.py --url haiku --parallel 4 --split $SP --transcripts $TR --out runs/student/s5-$P-haiku1p 2>&1 | tee -a $R
done
