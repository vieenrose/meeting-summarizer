#!/bin/bash
# 2026-11-10 second q38 judge (GPU0, port 8792, PID $1) for rdb2 passes 2-3: judges fully sampled sets in the reverse order of
# scripts/spark_rd_b.sh (which skips a set once its report exists). Stops its judge server when the 16 reports of passes 0-3 exist.
cd ~/meeting-summarizer; R=reports/spark_rdb.txt; Q=$1
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
n16() { ls reports/spark/rdb2-{moneyshow,ivod,alimeeting,aishell4}-s{0..3}-flat.json 2>/dev/null | wc -l; }
while [ "$(n16)" -lt 16 ] && kill -0 $Q 2>/dev/null; do did=0
  for k in 3 2; do for s in aishell4:data/aishell4/transcripts alimeeting:data/alimeeting/transcripts ivod:data/v2/transcripts moneyshow:data/moneyshow/transcripts; do D=${s%%:*}; TR=${s#*:}; C=rdb2-$D-s$k
    [ -s reports/spark/$C-flat.json ] && continue
    [ "$(ls runs/student/${C}raw 2>/dev/null | wc -l)" -ge "$(ls runs/student/rdb2-$D-s0raw | wc -l)" ] || continue
    pgrep -f "candidate runs/student/$C-fla[t]" >/dev/null && continue   # the main script is on it
    rm -rf runs/student/$C-flat2; python3 eval/flatten_sections.py runs/student/${C}raw runs/student/$C-flat2
    [ -d runs/student/$C-flat ] || cp -r runs/student/$C-flat2 runs/student/$C-flat
    python3 eval/judge_prose_tx.py --candidate runs/student/$C-flat --judge-url http://127.0.0.1:8792/v1 --judge-model q38 --parallel 4 --retrieve-uncited --split data/split_rdb_$D.json --transcripts $TR --out reports/spark/$C-flat.json 2>&1 | tail -n 1 | sed "s/^/$C (judge2) /" >> $R
    did=1; break 2
  done; done
  [ $did = 0 ] && sleep 60
done
kill $Q 2>/dev/null; echo "judge2 done $(date -u +%H:%M)"
