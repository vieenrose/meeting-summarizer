#!/usr/bin/env bash
# 2026-10-28: redo q12 Haiku judgements that failed during a transient CLI limit on 10-27 night.
cd /home/luigi/meeting-summarizer; R=reports/compress_night.txt
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
J="--judge-url haiku --judge-model haiku"; D=q12 SP=data/split_rt_quick12.json TR=data/v2/transcripts G=runs/v2/w4000
j() { local t=$1
  [ -f reports/judge_prose_haiku_$t.json ] || python3 eval/judge_prose.py --units --candidate runs/student/$t $J --parallel 8 --split $SP --gold $G --out reports/judge_prose_haiku_$t.json 2>&1 | tail -1 | tee -a $R
  [ -f reports/judge_prose_tx_haiku_$t.json ] || python3 eval/judge_prose_tx.py --candidate runs/student/$t $J --split $SP --transcripts $TR --out reports/judge_prose_tx_haiku_$t.json 2>&1 | tail -1 | tee -a $R
  [ -n "${2:-}" ] && [ ! -f reports/retention_haiku_$t.json ] && python3 eval/judge_retention.py --orig runs/student/$2 --short runs/student/$t $J --parallel 8 --out reports/retention_haiku_$t.json 2>&1 | tail -1 | tee -a $R; true; }
for A in e2bOPD e4bOPD; do j s5-$D-$A; j c0-$D-$A s5-$D-$A; done; j c1-$D-e4bOPD s5-$D-e4bOPD
j s5-$D-e2bC1; j c2-$D-e2bC1 s5-$D-e2bOPD
for X in s5-$D-e2bOPD c1-$D-e4bOPD; do f=reports/readability_haiku_c2vs$X.json; [ -f $f ] || python3 eval/judge_readability.py --a runs/student/$X --b runs/student/c2-$D-e2bC1 $J --out $f 2>&1 | tail -1 | tee -a $R; done
echo "$(date +%m-%d\ %H:%M) Q12 REJUDGE DONE" | tee -a $R
