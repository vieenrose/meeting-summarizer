#!/usr/bin/env bash
# usage: qa_think2.sh PORT DOMAIN...   (answerer thinking xhigh, MCQ, q38 RD summaries)
cd ~/meeting-summarizer; export QA_THINK=1; PORT=$1; shift; PAR=$1; shift
for P in "$@"; do C=q38rd-$P
  python3 eval/qa_score_mcq.py data/qa_big_mcq/$P runs/student/$C reports/qa_big/$C.think.mcq.json --url http://127.0.0.1:$PORT/v1 --parallel $PAR 2>&1 | tail -n 1 | sed "s/^/THINK $P /" >> reports/qa_think.txt; done
echo "DONE $* $(date +%H:%M)" >> reports/qa_think.txt
