#!/usr/bin/env bash
# MCQ restricted to salient facts (answer repeated >=2x in transcript) — Go judge. usage: qa_go_sal.sh TAG PREFIX
cd ~/meeting-summarizer; export QA_EFFORT=high QA_KEY_FILE=~/.secrets/opencode_key
for P in msdev q12 ali20; do python3 eval/qa_score_mcq.py data/qa_big_mcq_sal3/$P runs/student/$1-$P /tmp/sal3_$1_$P.json --url https://opencode.ai/inference/go/openai/v1 --model deepseek-v4.1-flash --parallel 12 2>&1 | tail -n 1 | sed "s/^/SAL3 $1 /" >> reports/qa_go.txt; done
