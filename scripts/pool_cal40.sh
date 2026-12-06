#!/usr/bin/env bash
# 2026-11-11 pool calibration on the 40-question questionnaire: score the 2 q38 samples (runs/tgtq, q38rdB-pool), keep items both answer (qa_cal.py),
# then score the 8 Spark control samples per meeting on the calibrated set (reward for the SFT row selection)
cd ~/meeting-summarizer; export QA_EFFORT=high QA_KEY_FILE=~/.secrets/opencode_key; R=reports/pool_cal40.txt; mkdir -p reports/pool_cal40
sc() { python3 eval/qa_score_mcq.py $1 runs/student/$2 $3 --url https://opencode.ai/inference/go/openai/v1 --model deepseek-v4.1-flash --parallel 8 2>&1 | tail -n 1 | cut -c1-250 >> $R; }
for D in moneyshow ivod alimeeting aishell4; do
  sc data/qa_s40_mcq2/$D tgtq-$D reports/pool_cal40/tgtq-$D.json; sc data/qa_s40_mcq2/$D q38rdB-pool-$D reports/pool_cal40/q38rdB-pool-$D.json
  python3 eval/qa_cal.py data/qa_s40_mcq2/$D reports/pool_cal40/tgtq-$D.json reports/pool_cal40/q38rdB-pool-$D.json data/qa_s40_cal/$D >> $R 2>&1
done; echo "POOLCAL DONE $(date +%H:%M)" >> $R
for D in moneyshow ivod alimeeting aishell4; do for s in 1 2 3 4 5 6 7 8; do C=pool-rdsft1p1t9s$s-$D; sc data/qa_s40_cal/$D $C reports/pool_cal40/$C.json; done; done
echo "POOLCAL40 DONE $(date +%H:%M)" >> $R
