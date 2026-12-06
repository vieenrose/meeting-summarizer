#!/usr/bin/env bash
# Repeat run of the v1 vs OPD1 MS-dev comparison (S5 conversion): fresh readings on the fused engine, then
# list conversion (cap 30, no overview), judge, so each arm has a second paired repetition for the CI.
# E2B and E4B run as two lanes. Engines: v1 = /dev/shm (sha-checked), OPD1 = runs/mobile.
cd /home/luigi/meeting-summarizer; R=reports/rep_msdev.txt; PY=~/.venvs/vllm/bin/python
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
J="--judge-url http://127.0.0.1:8700/v1 --judge-model judge"; REC="--rec=runs/v2/ms-gold-rec-dev"
S5="--list-cap 30 --list-frac 1.0 --no-overview"
DEPLOY4K="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096"
log() { echo "$(date +%m-%d_%H:%M) $*" | tee -a $R; }
serve() { # tag dir main wcache port
  nohup python3 eval/mfa_server.py --dir $2 --main $3 --fused --weight-cache $4 --ctx 4096 --workers 3 --threads 8 --port $5 \
    --log-prefix logs/mfa_rep$1 > logs/mfa_server_rep$1.log 2>&1 & echo $!
  until grep -qE "ready|failed" logs/mfa_server_rep$1.log; do sleep 3; done; }
arm() { # tag(e2bv1|e2bOPD|e4bv1|e4bOPD) dir main pp tg port
  local T=$1 DIR=$2 MAIN=$3 PP=$4 TG=$5 PORT=$6 o=runs/convert/s5rep-msdev-$1 t=s5rep-msdev-$1
  log "== $T reading (repeat)"
  env PREFIX=msdevrep SPLIT=data/split_msdev.json TR=data/moneyshow/transcripts PP=$PP TG=$TG \
    bash scripts/mfa_quick.sh $T $DIR $MAIN runs/mobile/rep-$T.wcache 4096 3 $PORT "$DEPLOY4K --notes-per-window 8" | tail -1 | tee -a $R
  local p=$(serve $T $DIR $MAIN runs/mobile/rep-$T.wcache $PORT)
  grep -q failed logs/mfa_server_rep$T.log && { log "$T serve failed"; kill $p 2>/dev/null; return; }
  python3 distill/convert_targets.py --journals runs/student/msdevrep-$T --only data/split_msdev.json --urls http://127.0.0.1:$PORT/v1 \
    --model x --parallel 3 --max-journal-chars 3900 --segment-min 20 --dense-list 500 $S5 --out $o > logs/$t.log 2>&1
  kill $p; wait $p 2>/dev/null
  $PY eval/prose_dir.py $o runs/student/msdevrep-$T runs/student/$t $t > /dev/null 2>&1
  $PY eval/judge_prose.py --units --candidate runs/student/$t $J --split data/split_msdev.json --gold runs/v2/ms-gold-dev \
    --out reports/judge_prose_$t.json 2>&1 | tail -1 | tee -a $R
  $PY eval/judge_prose_notes.py --dir $o $J --out reports/judge_prose_notes_$t.json 2>&1 | tail -1 | tee -a $R
  log "$T done"; }
lane_e2b() { arm e2bv1 /dev/shm/e2bfin.dir /dev/shm/e2b_fused.tflite 34.6 7.0 9398
             arm e2bOPD /dev/shm/e2bfin.dir runs/mobile/e2bOPD_fused.tflite 34.6 7.0 9398; log "LANE E2B DONE"; }
lane_e4b() { arm e4bv1 /dev/shm/e4bfin.dir /dev/shm/e4b_fused.tflite 43 4.1 9399
             arm e4bOPD /dev/shm/e4bfin.dir runs/mobile/e4bOPD_fused.tflite 43 4.1 9399; log "LANE E4B DONE"; }
lane_e2b & lane_e4b & wait
log "REP DONE"
