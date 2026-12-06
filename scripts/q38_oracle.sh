#!/usr/bin/env bash
# 2026-11-11 ceiling test: q38 RD, same length, fact list taken FROM the eval questionnaire (oracle, leaks the questions' facts) -> MCQ on Go judge
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub RD_SENT_CHARS=36 RD_LEN_A=800 RD_LEN_B=500
for X in "msdev data/split_msdev.json data/moneyshow/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts" "ali20 data/split_ali20.json data/alimeeting/transcripts"; do read P SP TR <<< "$X"; C=q38orc-$P
  python3 eval/tgt_go.py $SP $TR data/qa_big/$P runs/student/$C --parallel 8 --model q38 --url http://127.0.0.1:8791/v1/chat/completions > logs/rdb/$C.out 2>&1
  python3 eval/rd_shape.py $TR $C >> reports/qa_go.txt
done
bash scripts/qa_go.sh q38orc q38orc msdev q12 ali20
