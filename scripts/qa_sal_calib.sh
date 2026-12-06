#!/usr/bin/env bash
# 2026-11-11 user: questionnaire must give q38 a high score on all domains and zero-shot sub-4B / sub-2B models a medium-low one.
# Waits for qa_sal_build, scores calibration systems on the salient MCQ (Go judge), per-item results -> eval/qa_calib.py
cd ~/meeting-summarizer; until grep -q "QA_SAL DONE" reports/qa_sal.txt 2>/dev/null; do sleep 60; done
export QA_EFFORT=high QA_KEY_FILE=~/.secrets/opencode_key; R=reports/qa_sal.txt
for C in q38rd q38rd2x rd0 sparkf1.7B sparkf4B bolt4gb-s1; do for P in msdev q12 ali20; do
  D=runs/student/$C-$P; [ "$C" = bolt4gb-s1 ] && D=runs/student/bolt4gb-$P-s1; [ -d $D ] || continue
  python3 eval/qa_score_mcq.py data/qa_sal_mcq/$P $D reports/qa_big/calib-$C-$P.sal.mcq.json --url https://opencode.ai/inference/go/openai/v1 --model deepseek-v4.1-flash --parallel 12 2>&1 | tail -n 1 | sed "s/^/CALIB $C /" >> $R; done; done
echo "CALIB DONE $(date +%H:%M)" >> $R
