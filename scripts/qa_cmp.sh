#!/usr/bin/env bash
# 2026-11-11 user: add Gemma-4-E2B (agent, OPD) and LFM3-1.7B (one-pass SFT p500f1) to the questionnaire comparison. Runs after qa_big2.sh.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub; R=reports/qa_cmp.txt
while kill -0 3693919 2>/dev/null; do sleep 60; done
for T in msdev q12 ali20; do for C in c0-$T-e2bOPD c0-$T-e4bOPD d5f-p500f1-$T-s1 d5f-p500f1-$T-s2; do [ -d runs/student/$C ] || continue
  python3 eval/qa_score.py data/qa_big/$T runs/student/$C reports/qa_big/$C.json 2>&1 | tail -n 1 >> $R
  python3 eval/qa_score_mcq.py data/qa_big_mcq/$T runs/student/$C reports/qa_big/$C.mcq.json 2>&1 | tail -n 1 >> $R; done; done
echo "CMP DONE $(date -u +%H:%M)" >> $R
