#!/usr/bin/env bash
# 2026-11-04: after GEN DONE dpoc0, Haiku --retrieve-uncited on the dev outputs.
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub; R=reports/dev_judge_ret/README.txt
until grep -q "GEN DONE dpoc0\|failed\|died" reports/lfm3_c0_dpo_gen.txt 2>/dev/null; do sleep 60; done
grep -q "GEN DONE dpoc0" reports/lfm3_c0_dpo_gen.txt || exit 1
for S in "msdev data/split_msdev.json data/moneyshow/transcripts" "ali20 data/split_ali20.json data/alimeeting/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts"; do read P SP TR <<< "$S"
  python3 eval/judge_prose_tx.py --candidate runs/student/dev-dpoc0-$P --judge-url haiku --judge-model haiku --parallel 4 --retrieve-uncited --split $SP --transcripts $TR --out reports/dev_judge_ret/tx_dpoc0-$P.json 2>&1 | tail -1 >> $R
done; echo "$(date +%m-%d\ %H:%M) DPOC0 JUDGE DONE" >> $R
