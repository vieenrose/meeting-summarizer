#!/usr/bin/env bash
# 2026-11-11 user: reference — q38 itself in the RD format (same RD+plan prompt + hard limit, NO fact list), scored by the dev questionnaires.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub RD_SENT_CHARS=36 RD_LEN_A=800 RD_LEN_B=500 RD_LEN_SCALE=2; R=reports/qa_q38rd2x.txt
for X in "msdev data/split_msdev.json data/moneyshow/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts" "ali20 data/split_ali20.json data/alimeeting/transcripts"; do read P SP TR <<< "$X"; C=q38rd2x-$P
  python3 eval/tgt_go.py $SP $TR /nonexistent runs/student/$C --parallel 8 --model q38 --url http://127.0.0.1:8791/v1/chat/completions > logs/rdb/$C.out 2>&1
  python3 eval/rd_shape.py $TR $C >> $R
  python3 eval/qa_score_mcq.py data/qa_big_mcq/$P runs/student/$C reports/qa_big/$C.mcq.json 2>&1 | tail -n 1 >> $R
  python3 eval/qa_score.py data/qa_big/$P runs/student/$C reports/qa_big/$C.json 2>&1 | tail -n 1 >> $R
done; echo "Q38RD2X DONE $(date +%H:%M)" >> $R
