#!/bin/bash
# 2026-11-10 coverage levers on rdsft10 Q4 (no training): arms = "TAG|ENV|FLAGS". Own server on 8798 (thinking budget 512, used only with --think).
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
R=reports/spark_rdcov.txt; BIN=~/llama.cpp-lfm3/build-cuda/bin; SETS=${SETS:-msdev}
CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m ~/spark-rd/spark-rdsft10.gguf --jinja -ngl 999 -c 262144 --parallel 4 --no-context-shift --reasoning auto --reasoning-budget 512 --port 8798 > logs/cov/srv.log 2>&1 & G=$!
until curl -sf localhost:8798/v1/models >/dev/null; do sleep 3; kill -0 $G 2>/dev/null || { echo "server died" >> $R; exit 1; }; done
for ARM in "$@"; do IFS='|' read TAG EV FL <<< "$ARM"
  for X in "msdev data/split_msdev.json data/moneyshow/transcripts runs/v2/ms-gold-dev" "q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000" "ali20 data/split_ali20.json data/alimeeting/transcripts runs/v2/ali-gold"; do read P SP TR GO <<< "$X"; C=rdsft10$TAG-$P
    [[ " $SETS " == *" $P "* ]] || continue
    echo "== $C  env[$EV] flags[$FL] $(date -u +%H:%M)" >> $R
    env $EV python3 eval/onepass_summary.py --url http://127.0.0.1:8798/v1 --model spark --prose-rd $FL --max-tokens 3000 --parallel 4 --seed 1 --split $SP --transcripts $TR --out runs/student/$C > logs/cov/$C.out 2>&1
    python3 eval/rd_shape.py $TR $C >> $R
    rm -rf runs/student/$C-flat; python3 eval/flatten_sections.py runs/student/$C runs/student/$C-flat
    python3 eval/judge_prose_tx.py --candidate runs/student/$C-flat --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --retrieve-uncited --split $SP --transcripts $TR --out reports/spark/q38_$C.json 2>&1 | tail -n 1 | sed 's/^/q38judge /' >> $R
    python3 eval/judge_prose.py --units --candidate runs/student/$C-flat --split $SP --gold $GO --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --out reports/coverage/$C.json 2>&1 | tail -n 1 >> $R
  done
done; kill $G; wait $G 2>/dev/null; echo "COV DONE" >> $R
