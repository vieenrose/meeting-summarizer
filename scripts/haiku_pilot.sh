#!/usr/bin/env bash
# 2026-11-12 user authorised Haiku 5.5 low for data preparation. Pilot: Haiku RD summaries of the 43 dev meetings (~$0.6), scored like the q38 targets
# (calibrated MCQ + q38 contradiction) before any target generation on the 212 pool meetings.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub RD_SENT_CHARS=36 RD_LEN_A=800 RD_LEN_B=500
R=reports/haiku_pilot.txt; echo "== start $(date +%H:%M)" >> $R
for X in "msdev data/split_msdev.json data/moneyshow/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts" "ali20 data/split_ali20.json data/alimeeting/transcripts"; do read P SP TR <<< "$X"; C=haikurd-$P
  python3 eval/onepass_summary.py --url haiku --model haiku --prose-rd --rd-plan --max-tokens 4000 --parallel 4 --seed 1 --split $SP --transcripts $TR --out runs/student/$C > logs/rdb/$C.out 2>&1
  python3 eval/rd_shape.py $TR $C >> $R
  QA_THINK=1 python3 eval/qa_score_mcq.py data/qa_s40_cal/$P runs/student/$C reports/dev_q38judge/$C.json --url http://127.0.0.1:8791/v1 --model q38 --parallel 4 2>&1 | tail -n 1 | cut -c1-250 >> $R
  python3 eval/mcq_fix_unparsed.py reports/dev_q38judge/$C.json data/qa_s40_cal/$P >> logs/rdb/fix_$C.log 2>&1
  rm -rf runs/student/$C-flat; python3 eval/flatten_sections.py runs/student/$C runs/student/$C-flat
  python3 eval/judge_prose_tx.py --candidate runs/student/$C-flat --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 6 --retrieve-uncited --split $SP --transcripts $TR --out reports/spark/q38_$C.json 2>&1 | tail -n 1 | sed 's/^/q38judge /' >> $R
done; echo "PILOT DONE $(date +%H:%M)" >> $R
