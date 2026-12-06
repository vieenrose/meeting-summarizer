#!/usr/bin/env bash
# 2026-11-11 review of round mcq1: greedy alone is too noisy → also T=0.9 seeds per model on dev. Generation on GPU0 (port 8798, apart from the chain's 8797),
# q38 thinking judge on GPU1. Usage: dev_t9.sh "TAG:GGUF:SEEDS ..." [GREEDY_TAG_FOR_CONTRADICTION]   e.g. "mcq1t1:spark-mcq1t1.gguf:1 2 3"
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub RD_SENT_CHARS=36 RD_LEN_A=800 RD_LEN_B=500; R=reports/spark_mcq1_t9.txt; BIN=~/llama.cpp-lfm3/build-cuda/bin
DS=("msdev data/split_msdev.json data/moneyshow/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts" "ali20 data/split_ali20.json data/alimeeting/transcripts"); CS=""
IFS=';' read -ra JOBS <<< "$1"
for J in "${JOBS[@]}"; do IFS=: read T M SEEDS <<< "$J"
  CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m ~/spark-rd/$M --jinja -ngl 999 -c 262144 --parallel 4 --no-context-shift --reasoning off --port 8798 > logs/rdb/srv_t9_$T.log 2>&1 & G=$!
  until curl -sf localhost:8798/v1/models >/dev/null; do sleep 3; kill -0 $G 2>/dev/null || { echo "server died $T" >> $R; exit 1; }; done
  for X in "${DS[@]}"; do read P SP TR <<< "$X"; for s in $SEEDS; do
    python3 eval/onepass_summary.py --url http://127.0.0.1:8798/v1 --model spark --prose-rd --rd-grammar --rd-plan --temperature 0.9 --max-tokens 4000 --parallel 4 --seed $s --split $SP --transcripts $TR --out runs/student/${T}t9s$s-$P > logs/rdb/${T}t9s$s-$P.out 2>&1; done; done
  kill $G; wait $G 2>/dev/null; for s in $SEEDS; do CS="$CS ${T}t9s$s"; done; done
echo "$(date +%H:%M) generation done:$CS" >> $R
for C in $CS; do for X in "${DS[@]}"; do read P SP TR <<< "$X"
  QA_THINK=1 python3 eval/qa_score_mcq.py data/qa_s40_cal/$P runs/student/$C-$P reports/dev_q38judge/$C-$P.json --url http://127.0.0.1:8791/v1 --model q38 --parallel 6 2>&1 | tail -n 1 | cut -c1-250 >> $R; done; done
[ -n "$2" ] && for X in "${DS[@]}"; do read P SP TR <<< "$X"; C=$2-$P; rm -rf runs/student/$C-flat; python3 eval/flatten_sections.py runs/student/$C runs/student/$C-flat > /dev/null
  python3 eval/rd_shape.py $TR $C >> $R
  python3 eval/judge_prose_tx.py --candidate runs/student/$C-flat --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 8 --retrieve-uncited --split $SP --transcripts $TR --out reports/spark/q38_$C.json 2>&1 | tail -n 1 | sed 's/^/q38judge /' >> $R; done
echo "T9 DONE $(date +%H:%M)" >> $R
