#!/usr/bin/env bash
# 2026-11-11 review: judge floor (each questionnaire scored on ANOTHER meeting's q38 summary: expected ~0 correct) and the real bar (E4B mobile-v2 outputs) on the salient MCQ
cd ~/meeting-summarizer; export QA_EFFORT=high QA_KEY_FILE=~/.secrets/opencode_key; R=reports/qa_floor_bar.txt
for P in msdev q12 ali20; do for C in q38rdSHUF-$P s5-$P-e4bOPD; do [ -d runs/student/$C ] || { echo "missing $C" >> $R; continue; }
  python3 eval/qa_score_mcq.py data/qa_sal_mcq2/$P runs/student/$C reports/qa_big/calib2-$C.mcq.json --url https://opencode.ai/inference/go/openai/v1 --model deepseek-v4.1-flash --parallel 8 2>&1 | tail -n 1 | cut -c1-250 >> $R; done; done
echo "FLOORBAR DONE $(date +%H:%M)" >> $R
