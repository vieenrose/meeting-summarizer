#!/usr/bin/env bash
# 2026-11-11 the 8 longest IVOD pool sessions overflowed 65k/slot with --parallel 4: regenerate with --parallel 2 (131k/slot), 8 seeds, then MCQ score
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub; R=reports/pool_candL.txt; BIN=~/llama.cpp-lfm3/build-cuda/bin
CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m ~/spark-rd/spark-rdsft1p1.gguf --jinja -ngl 999 -c 262144 --parallel 2 --no-context-shift --reasoning off --port 8796 > logs/cov/srv_poolcandL.log 2>&1 & G=$!
until curl -sf localhost:8796/v1/models >/dev/null; do sleep 3; kill -0 $G 2>/dev/null || { echo "server died" >> $R; exit 1; }; done
for s in 1 2 3 4 5 6 7 8; do C=pool-rdsft1p1t9s$s-ivodL
  env RD_SENT_CHARS=36 RD_LEN_A=800 RD_LEN_B=500 python3 eval/onepass_summary.py --url http://127.0.0.1:8796/v1 --model spark --prose-rd --rd-grammar --rd-plan --temperature 0.9 --max-tokens 4000 --parallel 2 --seed $s --split data/split_rdb_ivodL.json --transcripts data/v2/transcripts --out runs/student/$C > logs/cov/$C.out 2>&1
  echo "gen $C $(ls runs/student/$C | wc -l) $(date +%H:%M)" >> $R
done; kill $G; wait $G 2>/dev/null; echo "POOLCANDL DONE $(date +%H:%M)" >> $R
until grep -q "POOLSCORE2 DONE" reports/pool_score.txt; do sleep 60; done
export QA_EFFORT=high QA_KEY_FILE=~/.secrets/opencode_key
for s in 1 2 3 4 5 6 7 8; do C=pool-rdsft1p1t9s$s-ivodL
  python3 eval/qa_score_mcq.py data/qa_salpool_mcq2/ivodL runs/student/$C reports/pool_mcq/$C.json --url https://opencode.ai/inference/go/openai/v1 --model deepseek-v4.1-flash --parallel 8 2>&1 | tail -n 1 | cut -c1-260 >> $R; done
echo "POOLSCOREL DONE $(date +%H:%M)" >> $R
