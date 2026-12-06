#!/usr/bin/env bash
# 2026-11-11 independent check of the calibrated questionnaire: a SECOND q38 RD sample (same length, not used for item selection) scored on the full salient MCQ
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub RD_SENT_CHARS=36 RD_LEN_A=800 RD_LEN_B=500; R=reports/qa_cal_check.txt
for X in "msdev data/split_msdev.json data/moneyshow/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts" "ali20 data/split_ali20.json data/alimeeting/transcripts"; do read P SP TR <<< "$X"; C=q38rdB-$P
  python3 eval/tgt_go.py $SP $TR /nonexistent runs/student/$C --parallel 4 --model q38 --url http://127.0.0.1:8791/v1/chat/completions > logs/rdb/$C.out 2>&1
  QA_EFFORT=high QA_KEY_FILE=~/.secrets/opencode_key python3 eval/qa_score_mcq.py data/qa_sal_mcq2/$P runs/student/$C reports/qa_big/calib2-q38rdB-$P.mcq.json --url https://opencode.ai/inference/go/openai/v1 --model deepseek-v4.1-flash --parallel 8 2>&1 | tail -n 1 | cut -c1-250 >> $R
done; echo "CALCHECK DONE $(date +%H:%M)" >> $R
