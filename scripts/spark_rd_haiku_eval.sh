#!/usr/bin/env bash
# 2026-11-10: Haiku judge (the bar's judge) on the rdsft1 eval outputs, after scripts/spark_rd_sft.sh logs "rdsft1 DONE".
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub; R=reports/spark_rd.txt; T=${T:-rdsft1}
until grep -q "$T DONE" $R; do sleep 120; done
for e in 0 1; do for S in "msdev data/split_msdev.json data/moneyshow/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts" "ali20 data/split_ali20.json data/alimeeting/transcripts"; do read P SP TR <<< "$S"; C=$T$e-$P
  python3 eval/judge_prose_tx.py --candidate runs/student/$C-flat --judge-url haiku --judge-model haiku --parallel 4 --retrieve-uncited --split $SP --transcripts $TR --out reports/spark/haiku_$C.json 2>&1 | tail -n 1 | sed 's/^/haiku /' >> $R
done; done
echo "$(date +%m-%d\ %H:%M) $T HAIKU_DONE" >> $R
