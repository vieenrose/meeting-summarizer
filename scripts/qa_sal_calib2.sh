#!/usr/bin/env bash
# 2026-11-11 calibration on the refilled salient MCQ (data/qa_sal_mcq2): q38 must score high, zero-shot sub-4B / sub-2B medium-low. Go judge deepseek high, per-item results kept.
cd ~/meeting-summarizer; export QA_EFFORT=high QA_KEY_FILE=~/.secrets/opencode_key; R=reports/qa_sal2.txt
for C in q38rd q38rd2x rd0 sparkf1.7B sparkf4B bolt4gb-s1 txref; do for P in msdev q12 ali20; do
  D=runs/student/$C-$P; [ "$C" = bolt4gb-s1 ] && D=runs/student/bolt4gb-$P-s1; [ -d $D ] || continue
  python3 eval/qa_score_mcq.py data/qa_sal_mcq2/$P $D reports/qa_big/calib2-$C-$P.mcq.json --url https://opencode.ai/inference/go/openai/v1 --model deepseek-v4.1-flash --parallel 12 2>&1 | tail -n 1 | sed "s/^/CALIB2 $C /" >> $R; done; done
echo "CALIB2 DONE $(date +%H:%M)" >> $R
