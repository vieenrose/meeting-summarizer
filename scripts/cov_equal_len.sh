#!/bin/bash
# 2026-11-10 lever 1: E4B OPD coverage at the RD budget, same judge (q38) as the Spark RD numbers.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
R=reports/spark_cov_equal.txt
for X in "msdev data/split_msdev.json data/moneyshow/transcripts runs/v2/ms-gold-dev" "q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000" "ali20 data/split_ali20.json data/alimeeting/transcripts runs/v2/ali-gold"; do read P SP TR GO <<< "$X"
  python3 eval/budget_truncate.py runs/student/$P-e4bOPD $TR runs/student/e4bOPD-$P-rd > logs/cov/trunc-$P.out
  python3 eval/budget_truncate.py runs/student/$P-e4bOPD $TR runs/student/e4bOPD-$P-like --like runs/student/rdsft10g2-$P-flat >> logs/cov/trunc-$P.out
  for C in $P-e4bOPD e4bOPD-$P-rdhead e4bOPD-$P-rdspread e4bOPD-$P-likespread; do
    echo -n "$C " >> $R
    python3 eval/judge_prose.py --units --candidate runs/student/$C --split $SP --gold $GO --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --out reports/coverage/q38eq_$C.json 2>&1 | tail -n 1 >> $R
  done
done
echo DONE >> $R
