#!/bin/bash
# 2026-11-10 dense meetings (user: length may grow if readability holds). Arms "TAG|ENV|SETS" on rdsft10 Q4 + grammar, existing
# sampler server 8793, judge = second q38 on 8792 (falls back to 8791). Report reports/spark_rddense.txt.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
R=reports/spark_rddense.txt
for ARM in "$@"; do IFS='|' read TAG EV SETS <<< "$ARM"
  for X in "msdev data/split_msdev.json data/moneyshow/transcripts runs/v2/ms-gold-dev" "q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000" "ali20 data/split_ali20.json data/alimeeting/transcripts runs/v2/ali-gold"; do read P SP TR GO <<< "$X"; C=${PFX:-rdsft10}$TAG-$P
    [[ " $SETS " == *" $P "* ]] || continue
    JU=8792; curl -sf localhost:8792/v1/models >/dev/null || JU=8791
    echo "== $C  env[$EV] $(date -u +%H:%M)" >> $R
    env RD_SENT_CHARS=36 $EV python3 eval/onepass_summary.py --url http://127.0.0.1:${PORT:-8793}/v1 --model spark --prose-rd --rd-grammar $FL --max-tokens 4000 --parallel 2 --seed $(echo "$EV" | grep -oP "SEEDX=\K[0-9]+" || echo 1) --split $SP --transcripts $TR --out runs/student/$C > logs/cov/$C.out 2>&1
    env $EV python3 eval/rd_shape.py $TR $C >> $R
    rm -rf runs/student/$C-flat; python3 eval/flatten_sections.py runs/student/$C runs/student/$C-flat
    python3 eval/judge_prose_tx.py --candidate runs/student/$C-flat --judge-url http://127.0.0.1:$JU/v1 --judge-model q38 --parallel 4 --retrieve-uncited --split $SP --transcripts $TR --out reports/spark/q38_$C.json 2>&1 | tail -n 1 | sed 's/^/q38judge /' >> $R
    python3 eval/judge_prose.py --units --candidate runs/student/$C-flat --split $SP --gold $GO --judge-url http://127.0.0.1:$JU/v1 --judge-model q38 --parallel 4 --out reports/coverage/$C.json 2>&1 | tail -n 1 >> $R
  done
done; echo "DENSE DONE" >> $R
