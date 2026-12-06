#!/usr/bin/env bash
# 2026-11-11 sanity check (user doubt): reader gets the FULL transcript instead of a summary; expected near-ceiling.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub; R=reports/qa_txref.txt
for P in ali20 msdev q12; do C=txref-$P
  python3 eval/qa_score_mcq.py data/qa_big_mcq/$P runs/student/$C reports/qa_big/$C.mcq.json 2>&1 | tail -n 3 >> $R; done; echo "TXREF DONE $(date +%H:%M)" >> $R
