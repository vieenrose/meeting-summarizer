#!/usr/bin/env bash
# 2026-11-11 user: E4B agentic is strong on content but weak on format. Score the existing E4B outputs already rewritten to the RD format
# (e4bOPD-{set}-rdspread / rdhead) on the questionnaire: how much content survives the readable format? Runs after qa_cmp.sh.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub; R=reports/qa_cmp.txt
while kill -0 3710159 2>/dev/null; do sleep 60; done
for T in msdev q12 ali20; do for C in e4bOPD-$T-rdspread e4bOPD-$T-rdhead; do [ -d runs/student/$C ] || continue
  python3 eval/qa_score.py data/qa_big/$T runs/student/$C reports/qa_big/$C.json 2>&1 | tail -n 1 >> $R
  python3 eval/qa_score_mcq.py data/qa_big_mcq/$T runs/student/$C reports/qa_big/$C.mcq.json 2>&1 | tail -n 1 >> $R; done; done
echo "CMP2 DONE $(date -u +%H:%M)" >> $R
