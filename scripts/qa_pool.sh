#!/usr/bin/env bash
# 2026-11-11 v4 training questionnaires: the rdb pool (212 sessions, no dev session), 16 slices x 7 questions, open form (q38 local).
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub; R=reports/qa_pool.txt
for p in ${WAITPIDS:-}; do while kill -0 $p 2>/dev/null; do sleep 20; done; done
for s in moneyshow:data/moneyshow/transcripts ivod:data/v2/transcripts alimeeting:data/alimeeting/transcripts aishell4:data/aishell4/transcripts; do D=${s%%:*}
  python3 eval/qa_build.py data/split_rdb_$D.json ${s#*:} data/qa_pool/$D --slices 16 --per 7 --parallel 4 2>&1 | tail -n 1 | cut -c1-600 >> $R
done; echo "POOL DONE $(date -u +%H:%M)" >> $R
