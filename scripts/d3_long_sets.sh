#!/usr/bin/env bash
# 2026-11-16 d3 coverage of a long-set arm, one questionnaire dir per set (data/v5long/qa_{set}).
# v5_lora_eval.sh scores *long sets against the pooled dir (15 questionnaires, 9-11 "missing" per set) and its d3 dies when
# other Bolt servers share the GPU; this rescoring overwrites reports/dev_d3/{ARM}-n{N}k-{set}-s{seed}.json (read by eval/arm_boot.py).
# usage: [QCHUNK=5] scripts/d3_long_sets.sh ARM N [GPU=0] [SEEDS="1 2 3 4"]
# --qchunk 5 changes < 1 % of answers, no bias. d3 (16 GB weights) needs ~25 GB free: beside 2 Bolt servers (~20 GB free)
# it dies on the first long summary (>= ~2000 chars) whatever the chunk size -> run it when at most 1 Bolt server is up.
cd ~/meeting-summarizer; ARM=$1; N=$2; GPU=${3:-0}; SEEDS=${4:-"1 2 3 4"}; A=""
for d in ivlong mslong alilong; do for s in $SEEDS; do C=$ARM-n${N}k-$d-s$s
  [ -d runs/student/$C ] && A="$A data/v5long/qa_$d runs/student/$C reports/dev_d3/$C.json"; done; done
[ -z "$A" ] && { echo "no run for $ARM n${N}k"; exit 1; }
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$GPU ~/.venvs/d3/bin/python eval/qa_score_d3.py $A --qchunk ${QCHUNK:-5} 2>&1 | grep "^d3\|out of memory"
