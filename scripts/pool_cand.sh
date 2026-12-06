#!/usr/bin/env bash
# 2026-11-11 candidates on the TRAINING pool for MCQ-reward FT: control rdsft1p1 + grammar + plan, temperature 0.9, 4 seeds, GPU0.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub; R=reports/pool_cand.txt; BIN=~/llama.cpp-lfm3/build-cuda/bin
while nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 | awk '{exit !($1>4000)}'; do sleep 5; done
CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m ~/spark-rd/spark-rdsft1p1.gguf --jinja -ngl 999 -c 262144 --parallel 4 --no-context-shift --reasoning off --port 8796 > logs/cov/srv_poolcand.log 2>&1 & G=$!
until curl -sf localhost:8796/v1/models >/dev/null; do sleep 3; kill -0 $G 2>/dev/null || { echo "server died" >> $R; exit 1; }; done
for s in 1 2 3 4; do for X in "moneyshow data/moneyshow/transcripts" "ivod data/v2/transcripts" "alimeeting data/alimeeting/transcripts" "aishell4 data/aishell4/transcripts"; do read D TR <<< "$X"; C=pool-rdsft1p1t9s$s-$D
  env RD_SENT_CHARS=36 RD_LEN_A=800 RD_LEN_B=500 python3 eval/onepass_summary.py --url http://127.0.0.1:8796/v1 --model spark --prose-rd --rd-grammar --rd-plan --temperature 0.9 --max-tokens 4000 --parallel 4 --seed $s --split data/split_rdb_$D.json --transcripts $TR --out runs/student/$C > logs/cov/$C.out 2>&1
  echo "gen $C $(ls runs/student/$C | wc -l) $(date +%H:%M)" >> $R
done; done; kill $G; wait $G 2>/dev/null; echo "POOLCAND DONE $(date +%H:%M)" >> $R
