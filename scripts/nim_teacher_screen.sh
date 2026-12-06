#!/usr/bin/env bash
# 2026-11-12 NIM large models as RD teacher / reference on MS-dev (10 long meetings): same RD prompt as the student
# (no grammar: the proxy drops it), MCQ scored by q38 (port 8791). Proxy eval/nim_proxy.py on 8712.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub RD_SENT_CHARS=36 RD_LEN_A=800 RD_LEN_B=500
R=reports/nim_teacher_screen.txt; TR=data/moneyshow/transcripts
for X in "ultra550 nvidia/nemotron-3-ultra-550b-a55b" "g31 google/gemma-4-31b-it" "boltbf16 nvidia/nemotron-3.5-bolt-e4b"; do read T M <<< "$X"; C=nim-$T-msdev-s1
  python3 eval/onepass_summary.py --url http://127.0.0.1:8712/v1 --model $M --prose-rd --rd-plan --max-tokens 6000 --parallel 2 --temperature 0.5 --seed 1 --split data/split_msdev.json --transcripts $TR --out runs/student/$C > logs/rdb/$C.out 2>&1
  echo "$(date +%H:%M) $(python3 eval/rd_shape.py $TR $C 2>&1 | tail -1)" >> $R
  QA_THINK=1 python3 eval/qa_score_mcq.py data/qa_s40_cal/msdev runs/student/$C reports/dev_q38judge/$C.json --url http://127.0.0.1:8791/v1 --model q38 --parallel 6 2>&1 | tail -1 >> $R
done
echo "NIM TEACHER DONE $(date +%H:%M)" >> $R
