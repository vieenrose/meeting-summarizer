#!/usr/bin/env bash
# 2026-11-16 #80: mobile-v2 (E4B OPD1 agent, fused engine, CPU only) on the FROZEN final test (data/v5test, scripts/v5_test_freeze.py).
# Generated ONCE; nothing is judged here (contradiction / coverage are read once, with the final Bolt candidate).
# Same deploy arguments as scripts/mv2_long.sh / scripts/opd_eval.sh. Output: runs/student/s5-t{set}-e4bOPD. Restartable: finished sets are skipped.
# Waits for scripts/mv2_long.sh (same CPU cores, same port, same weight cache). usage: [DOMS="ms a4 ali ivod"] scripts/mv2_test.sh
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
R=reports/mv2_test.txt; T=e4bOPD; DIR=/dev/shm/e4bfin.dir; MAIN=runs/mobile/${T}_fused.tflite; WC=/dev/shm/mfa/${T}_long.wcache; PORT=9399; L=logs/mfa_server_test.log
until grep -q "MV2 LONG DONE\|serve failed" reports/mv2_long.txt || ! pgrep -f "scripts/mv2_long.sh" > /dev/null; do sleep 60; done
[ -d $DIR ] || cp -r /media/big-disk-2/shm_archive_20261103/e4bfin.dir $DIR; mkdir -p /dev/shm/mfa
DEPLOY="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096 --notes-per-window 8"
serve() { nohup python3 eval/mfa_server.py --dir $DIR --main $MAIN --fused --weight-cache $WC --ctx 4096 --workers 3 --threads 8 --port $PORT \
    --log-prefix logs/mfa_test > $L 2>&1 & SV=$!
  until grep -qE "ready|failed" $L; do sleep 3; done; }
stop() { K=$(pgrep -P $SV); kill $SV; wait $SV 2>/dev/null; sleep 2; for k in $K; do kill $k 2>/dev/null; done; }
tr_of() { case $1 in ms) echo data/moneyshow/transcripts;; ivod) echo data/v2/transcripts;; a4) echo data/aishell4/transcripts;; ali) echo data/alimeeting/transcripts;; esac; }
echo "$(date +%H:%M) MV2 TEST start" >> $R
for d in ${DOMS:-ms a4 ali ivod}; do SP=data/v5test/split_$d.json; TR=$(tr_of $d); J=runs/student/t$d-$T; C=runs/convert/s5-t$d-$T
  grep -q " t$d DONE" $R && continue
  echo "$(date +%H:%M) == t$d reading" >> $R
  serve; grep -q failed $L && { echo "serve failed" >> $R; exit 1; }
  python3 eval/realtime_agent.py --url http://127.0.0.1:$PORT/v1 --model "$T,cpu,4096" --parallel 3 --split $SP --transcripts $TR \
    --phone-pp 43 --phone-tg 4.1 --out $J $DEPLOY 2>&1 | grep -v -i warn | tail -n 3 >> $R
  stop; echo "$(date +%H:%M) == t$d convert" >> $R
  serve; grep -q failed $L && { echo "serve failed" >> $R; exit 1; }
  python3 distill/convert_targets.py --journals $J --only $SP --urls http://127.0.0.1:$PORT/v1 --model x --parallel 3 \
    --max-journal-chars 3900 --segment-min 20 --dense-list 500 --list-cap 30 --list-frac 1.0 --no-overview --out $C > logs/s5-t$d-$T.log 2>&1
  echo "convert rc=$? files=$(ls $C/*.json 2>/dev/null | wc -l)" >> $R
  python3 eval/prose_dir.py $C $J runs/student/s5-t$d-$T s5-t$d-$T >> $R 2>&1
  stop; echo "$(date +%H:%M) t$d DONE" >> $R
done; echo "MV2 TEST DONE $(date +%H:%M)" >> $R
