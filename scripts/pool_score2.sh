#!/usr/bin/env bash
# 2026-11-11 MCQ reward on the training pool: waits for the pool questionnaire and candidates, then scores each candidate (Go deepseek high, summary only)
cd ~/meeting-summarizer; export QA_EFFORT=high QA_KEY_FILE=~/.secrets/opencode_key; R=reports/pool_score.txt; mkdir -p reports/pool_mcq
until grep -q "SALPOOL DONE" reports/qa_sal_pool.txt && grep -q "POOLCAND2 DONE" reports/pool_cand.txt; do sleep 60; done
for D in moneyshow ivod alimeeting aishell4; do for s in 5 6 7 8; do C=pool-rdsft1p1t9s$s-$D
  python3 eval/qa_score_mcq.py data/qa_salpool_mcq2/$D runs/student/$C reports/pool_mcq/$C.json --url https://opencode.ai/inference/go/openai/v1 --model deepseek-v4.1-flash --parallel 8 2>&1 | tail -n 1 | cut -c1-260 >> $R; done; done
echo "POOLSCORE2 DONE $(date +%H:%M)" >> $R
