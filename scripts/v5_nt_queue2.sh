#!/usr/bin/env bash
# 2026-11-16 step 0, q38 queue after scripts/v5_nt_rejudge.sh (PID given): mobile-v2 on the long sets with line-bounded units
# (reports/v5_contr_lu/q38-s5-{set}-e4bOPD.json), then the questionnaires of the frozen test (scripts/v5_test_qa.sh, counts only).
# usage: scripts/v5_nt_queue2.sh PID_TO_WAIT
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
R=reports/v5_nt.txt; D=reports/v5_contr_lu
until ! kill -0 $1 2>/dev/null; do sleep 30; done
for d in mslong alilong ivlong; do C=runs/student/s5-$d-e4bOPD; O=$D/q38-s5-$d-e4bOPD.json
  [ -d $C ] && [ ! -f $O ] || continue
  [ $d = ivlong ] && ! grep -q "ivlong DONE" reports/mv2_long.txt && continue
  python3 eval/judge_prose_tx.py --candidate $C --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --retrieve-uncited \
    --split data/v5long/split_$d.json --transcripts data/v5long/transcripts --strip-titles --out $O 2>&1 | tail -n 1 >> $R
done; echo "QUEUE2 mv2 long DONE $(date +%H:%M)" >> $R
scripts/v5_test_qa.sh > logs/v5_test_qa.out 2>&1
