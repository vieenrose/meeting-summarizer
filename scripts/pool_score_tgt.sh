#!/usr/bin/env bash
# 2026-11-11 teacher targets on the pool (tgt = Go teacher, tgtq = q38) scored on the pool salient MCQ: item selection (q38 answers) + SFT target choice
cd ~/meeting-summarizer; export QA_EFFORT=high QA_KEY_FILE=~/.secrets/opencode_key; R=reports/pool_score.txt; mkdir -p reports/pool_mcq
until grep -q "POOLSCORE DONE" $R; do sleep 60; done
for D in moneyshow ivod alimeeting aishell4; do for C in tgtq-$D tgt-$D; do [ -d runs/student/$C ] || continue
  python3 eval/qa_score_mcq.py data/qa_salpool_mcq2/$D runs/student/$C reports/pool_mcq/$C.json --url https://opencode.ai/inference/go/openai/v1 --model deepseek-v4.1-flash --parallel 8 2>&1 | tail -n 1 | cut -c1-260 >> $R; done; done
echo "POOLTGT DONE $(date +%H:%M)" >> $R
