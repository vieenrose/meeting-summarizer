#!/usr/bin/env bash
# 2026-11-11 larger questionnaire (16 slices x 7 questions, ~100/session before gates): does per-session noise fall below the seed spread?
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub; R=reports/qa_big.txt; mkdir -p reports/qa_big
for S in "msdev|data/split_msdev.json|data/moneyshow/transcripts" "q12|data/split_rt_quick12.json|data/v2/transcripts" "ali20|data/split_ali20.json|data/alimeeting/transcripts"; do IFS='|' read T SP TR <<< "$S"
  python3 eval/qa_build.py $SP $TR data/qa_big/$T --slices 16 --per 7 2>&1 | tail -n 1 >> $R
  python3 eval/qa_mcq.py data/qa_big/$T data/qa_big_mcq/$T 2>&1 | tail -n 1 >> $R
done; echo "BUILD DONE $(date -u +%H:%M)" >> $R
for T in msdev q12 ali20; do
  for C in s5-$T-e4bOPD rdsft1p1u85s{2,3,4,5}-$T rdsft3p1s{2,3,4,5}-$T; do [ -d runs/student/$C ] || continue
    python3 eval/qa_score.py data/qa_big/$T runs/student/$C reports/qa_big/$C.json 2>&1 | tail -n 1 >> $R
    python3 eval/qa_score_mcq.py data/qa_big_mcq/$T runs/student/$C reports/qa_big/$C.mcq.json 2>&1 | tail -n 1 >> $R; done
done; echo "BIG DONE $(date -u +%H:%M)" >> $R
