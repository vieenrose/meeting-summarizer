#!/usr/bin/env bash
# 2026-11-11 user: MCQ judge on Go (deepseek-v4.1-flash, reasoning high), summary only. usage: qa_go.sh TAG CAND_PREFIX DOMAIN...
cd ~/meeting-summarizer; export QA_EFFORT=high QA_KEY_FILE=~/.secrets/opencode_key; TAG=$1; PRE=$2; shift 2
for P in "$@"; do C=$PRE-$P
  python3 eval/qa_score_mcq.py data/qa_big_mcq/$P runs/student/$C reports/qa_big/$C.go.mcq.json --url https://opencode.ai/inference/go/openai/v1 --model deepseek-v4.1-flash --parallel 12 2>&1 | tail -n 1 | sed "s/^/GO $TAG /" >> reports/qa_go.txt; done
echo "DONE $TAG $(date +%H:%M)" >> reports/qa_go.txt
