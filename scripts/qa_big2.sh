#!/usr/bin/env bash
# 2026-11-11 after qa_big.sh (killed: scorers overflowed on ~90 questions): redo the empty multiple-choice conversions, add trap questions
# (qa_trap.py: detail absent from the transcript, key E), then score in batches. Report reports/qa_big2.txt.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub; R=reports/qa_big2.txt; mkdir -p reports/qa_big
for S in "msdev|data/moneyshow/transcripts" "q12|data/v2/transcripts" "ali20|data/alimeeting/transcripts"; do IFS='|' read T TR <<< "$S"
  python3 eval/qa_mcq.py data/qa_big/$T data/qa_big_mcq/$T 2>&1 | tail -n 1 >> $R
  python3 eval/qa_trap.py data/qa_big_mcq/$T $TR 2>&1 | tail -n 1 >> $R
done; echo "BUILD2 DONE $(date -u +%H:%M)" >> $R
sc() { for T in msdev q12 ali20; do for C in "$@"; do C=${C/SET/$T}; [ -d runs/student/$C ] || continue
    [ -f reports/qa_big/$C.json ] || python3 eval/qa_score.py data/qa_big/$T runs/student/$C reports/qa_big/$C.json 2>&1 | tail -n 1 >> $R
    [ -f reports/qa_big/$C.mcq.json ] || python3 eval/qa_score_mcq.py data/qa_big_mcq/$T runs/student/$C reports/qa_big/$C.mcq.json 2>&1 | tail -n 1 >> $R; done; done; }
sc s5-SET-e4bOPD rdsft1p1u85s{2,3,4,5}-SET rdsft3p1s{2,3,4,5}-SET; echo "BIG2 DONE $(date -u +%H:%M)" >> $R
until grep -q "DIV QA DONE" reports/qa_div.txt 2>/dev/null || ! kill -0 3686646 2>/dev/null; do sleep 60; done
sc rdsft1p1t9s{2,3,4,5}-SET
for T in msdev q12 ali20; do for P in rdsft1p1u85 rdsft1p1t9 rdsft3p1; do python3 eval/qa_var.py reports/qa_big $T $P 2 3 4 5 2>&1 | cut -c1-260 >> $R; done; done
echo "ALL2 DONE $(date -u +%H:%M)" >> $R
