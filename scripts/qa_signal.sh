#!/usr/bin/env bash
# 2026-11-11 phase 1 (find an exploitable signal on Spark): 8 existing samples/session of the control (rdsft1p1, top-p .85 and temp .9, seeds 2-5)
# scored on the salient MCQ (data/qa_sal_mcq2) by the Go judge (deepseek high, summary only); per-item results in reports/qa_big/sig-*.json
cd ~/meeting-summarizer; export QA_EFFORT=high QA_KEY_FILE=~/.secrets/opencode_key; R=reports/qa_signal.txt
for P in msdev q12 ali20; do for C in rdsft1p1u85s{2,3,4,5} rdsft1p1t9s{2,3,4,5}; do [ -d runs/student/$C-$P ] || continue
  python3 eval/qa_score_mcq.py data/qa_sal_mcq2/$P runs/student/$C-$P reports/qa_big/sig-$C-$P.json --url https://opencode.ai/inference/go/openai/v1 --model deepseek-v4.1-flash --parallel 8 2>&1 | tail -n 1 | sed "s/^/SIG $C /" >> $R; done; done
echo "SIG DONE $(date +%H:%M)" >> $R
