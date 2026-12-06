#!/usr/bin/env bash
# 2026-11-12 user: new student = Bolt-E4B 4GB, Gemma-4-E4B or Spark-X2.6-4B (my choice). Zero-shot one-pass RD screen, same bench as the Spark control:
# calibrated MCQ (data/qa_s40_cal, q38 thinking judge on GPU1) + q38 contradiction, 3 dev domains. Existing outputs: bolt4gb-*-s1, sp4brds2-*.
# User 2026-11-12: Gemma-4-E4B removed (Bolt is a better E4B) -> judge-only script, GPU1.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub RD_SENT_CHARS=36 RD_LEN_A=800 RD_LEN_B=500
BIN=$HOME/llama.cpp-lfm3/build-cuda/bin; R=reports/student_screen.txt; mkdir -p logs/rdb reports/dev_q38judge
DOM=("msdev data/split_msdev.json data/moneyshow/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts" "ali20 data/split_ali20.json data/alimeeting/transcripts")
score() { for X in "${DOM[@]}"; do read P SP TR <<< "$X"; C=$1-$P$2; [ -d runs/student/$C ] || { echo "missing $C" >> $R; continue; }
    python3 eval/rd_shape.py $TR $C >> $R
    QA_THINK=1 python3 eval/qa_score_mcq.py data/qa_s40_cal/$P runs/student/$C reports/dev_q38judge/$C.json --url http://127.0.0.1:8791/v1 --model q38 --parallel 6 2>&1 | tail -n 1 | cut -c1-250 >> $R
    python3 eval/mcq_fix_unparsed.py reports/dev_q38judge/$C.json data/qa_s40_cal/$P >> logs/rdb/fix_$C.log 2>&1
    [ -s reports/spark/q38_$C.json ] && continue
    rm -rf runs/student/$C-flat; python3 eval/flatten_sections.py runs/student/$C runs/student/$C-flat
    python3 eval/judge_prose_tx.py --candidate runs/student/$C-flat --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 8 --retrieve-uncited --split $SP --transcripts $TR --out reports/spark/q38_$C.json 2>&1 | tail -n 1 | sed 's/^/q38judge /' >> $R
  done; }
echo "== screen start $(date +%H:%M)" >> $R
score bolt4gb -s1; score sp4brds2 ""
echo "SCREEN DONE $(date +%H:%M)" >> $R
