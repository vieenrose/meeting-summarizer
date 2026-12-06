#!/usr/bin/env bash
# 2026-10-25: is a Go model a qualified judge? Re-judge the 4 E2B/E4B v1/v2 MS-dev arms (40 sessions with Gemma-31B
# scores) with beam-free (effort low) and glm-5.3-flash; compare per-session coverage and the arm ranking.
cd /home/luigi/meeting-summarizer; T=/home/luigi/.claude/jobs/562fe6e9/tmp
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
for M in beam-free glm-5.3-flash; do for A in e2bv1 e2bOPD e4bv1 e4bOPD; do
  python3 eval/judge_prose.py --units --candidate runs/student/s5-msdev-$A --judge-url http://127.0.0.1:8710/v1 --judge-model $M \
    --parallel 4 --split data/split_msdev.json --gold runs/v2/ms-gold-dev --out reports/judge_prose_$M\_s5-msdev-$A.json 2>&1 | tail -1
done; done > reports/judge_calib.txt 2>&1
echo CALIB DONE >> reports/judge_calib.txt
