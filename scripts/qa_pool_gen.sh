#!/usr/bin/env bash
# 2026-11-11 v4 best-of-K material: K=8 samples (temperature 0.9, seeds 11-18) of the control on the 212 training-pool sessions, GPU0 (idle while
# q38 scores). Sampling only; scoring and selection depend on the gate (reports/qa_big2.txt). Arms runs/student/pool9s{seed}-{set}.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub; R=reports/qa_pool_gen.txt; BIN=~/llama.cpp-lfm3/build-cuda/bin
CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m ~/spark-rd/spark-rdsft1p1.gguf --jinja -ngl 999 -c 262144 --parallel 2 --no-context-shift --reasoning off --port 8797 > logs/cov/srv_qapool.log 2>&1 & G=$!
until curl -sf localhost:8797/v1/models >/dev/null; do sleep 3; kill -0 $G 2>/dev/null || { echo "server died" >> $R; exit 1; }; done
for s in 11 12 13 14 15 16 17 18; do for X in "moneyshow moneyshow" "ivod v2" "alimeeting alimeeting" "aishell4 aishell4"; do read P D <<< "$X"; C=pool9s$s-$P
  env RD_SENT_CHARS=36 RD_LEN_A=800 RD_LEN_B=500 python3 eval/onepass_summary.py --url http://127.0.0.1:8797/v1 --model spark --prose-rd --rd-grammar --rd-plan --temperature 0.9 --max-tokens 4000 --parallel 2 --seed $s --split data/split_rdb_$P.json --transcripts data/$D/transcripts --out runs/student/$C > logs/cov/$C.out 2>&1
  echo "gen $C $(ls runs/student/$C | wc -l) $(date -u +%H:%M)" >> $R
done; done; kill $G; wait $G 2>/dev/null; echo "POOLGEN DONE $(date -u +%H:%M)" >> $R
