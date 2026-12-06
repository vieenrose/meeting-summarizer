#!/usr/bin/env bash
# 2026-11-16 mobile-v2 (E4B OPD1 agent, fused engine, CPU only) on the long dev sets (data/v5long, distill/v5_long.py).
# Same deploy arguments as scripts/opd_eval.sh (laneB reading + s5 conversion). Output: runs/student/s5-{dom}-e4bOPD.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
R=reports/mv2_long.txt; T=e4bOPD; DIR=/dev/shm/e4bfin.dir; MAIN=runs/mobile/${T}_fused.tflite; WC=/dev/shm/mfa/${T}_long.wcache; PORT=9399
[ -d $DIR ] || cp -r /media/big-disk-2/shm_archive_20261103/e4bfin.dir $DIR; mkdir -p /dev/shm/mfa
DEPLOY="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096 --notes-per-window 8"
serve() { nohup python3 eval/mfa_server.py --dir $DIR --main $MAIN --fused --weight-cache $WC --ctx 4096 --workers 3 --threads 8 --port $PORT \
    --log-prefix logs/mfa_long > logs/mfa_server_long.log 2>&1 & SV=$!
  until grep -qE "ready|failed" logs/mfa_server_long.log; do sleep 3; done; }
stop() { K=$(pgrep -P $SV); kill $SV; wait $SV 2>/dev/null; sleep 2; for k in $K; do kill $k 2>/dev/null; done; }
for d in ${DOMS:-alilong mslong ivlong}; do SP=data/v5long/split_$d.json; TR=data/v5long/transcripts; J=runs/student/$d-$T; C=runs/convert/s5-$d-$T
  echo "$(date +%H:%M) == $d reading" >> $R
  serve; grep -q failed logs/mfa_server_long.log && { echo "serve failed" >> $R; exit 1; }
  python3 eval/realtime_agent.py --url http://127.0.0.1:$PORT/v1 --model "$T,cpu,4096" --parallel 3 --split $SP --transcripts $TR \
    --phone-pp 43 --phone-tg 4.1 --out $J $DEPLOY 2>&1 | grep -v -i warn | tail -n 3 >> $R
  stop; echo "$(date +%H:%M) == $d convert" >> $R
  serve; grep -q failed logs/mfa_server_long.log && { echo "serve failed" >> $R; exit 1; }
  python3 distill/convert_targets.py --journals $J --only $SP --urls http://127.0.0.1:$PORT/v1 --model x --parallel 3 \
    --max-journal-chars 3900 --segment-min 20 --dense-list 500 --list-cap 30 --list-frac 1.0 --no-overview --out $C > logs/s5-$d-$T.log 2>&1
  echo "convert rc=$? files=$(ls $C/*.json 2>/dev/null | wc -l)" >> $R
  python3 eval/prose_dir.py $C $J runs/student/s5-$d-$T s5-$d-$T >> $R 2>&1
  stop; echo "$(date +%H:%M) $d DONE" >> $R
done; echo "MV2 LONG DONE $(date +%H:%M)" >> $R
