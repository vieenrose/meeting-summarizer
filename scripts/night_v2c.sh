#!/usr/bin/env bash
# Night 2026-10-13, part D (user: validation must also cover the original, shorter / sparser datasets):
# after night_v2b.sh, for each model: v1 baseline on ali20 (reading + dense500), then for arms C and RC:
# q12 reading (if not done as the "best" arm) + section_precision + judge_prose_tx, dense500 on own and on frozen v1
# journals, paired bootstrap vs v1; same on ali20. Judge is up (left by night_v2b.sh).
set -uo pipefail
cd /home/luigi/meeting-summarizer; R=reports/night_v2.txt
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
J="--judge-url http://127.0.0.1:8700/v1 --judge-model judge"
DEPLOY4K="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096"
log() { echo "$(date +%H:%M) $*" | tee -a $R; }
until grep -q "NIGHT V2 DONE" $R; do sleep 300; done
until curl -sf localhost:8700/v1/models >/dev/null; do sleep 15; done
log "== part D: IVOD q12 + AliMeeting ali20 for v1 / C / RC"
serve() { nohup python3 eval/mfa_server.py --dir $2 --main $3 --fused --weight-cache $4 --ctx 4096 --workers 3 --threads 8 --port $5 \
    --log-prefix logs/mfa_$1 > logs/mfa_server_$1.log 2>&1 & echo $!
  until grep -qE "ready|failed" logs/mfa_server_$1.log; do sleep 3; done; }
score() { # run-name journals convert-out split gold pp tg
  local t=$1 Jr=$2 o=$3 SP=$4 G=$5
  { python3 eval/prose_dir.py $o $Jr runs/student/$t $t
    python3 eval/judge_prose.py --units --candidate runs/student/$t $J --split $SP --gold $G --out reports/judge_prose_$t.json 2>&1 | tail -1
    python3 eval/summary_metrics.py --report reports/judge_prose_$t.json --gold $G --journals $Jr --convert $o --phone-pp $6 --phone-tg $7
    python3 eval/judge_prose_notes.py --dir $o $J --out reports/judge_prose_notes_$t.json 2>&1 | tail -1; } > logs/$t.res 2>&1
  cat logs/$t.res >> $R; }
conv() { # name journals port split gold pp tg
  python3 distill/convert_targets.py --journals $2 --only $4 --urls http://127.0.0.1:$3/v1 --model x --parallel 3 \
    --max-journal-chars 3900 --segment-min 20 --dense-list 500 --out runs/convert/$1 > logs/$1.log 2>&1
  score $1 $2 runs/convert/$1 $4 $5 $6 $7; }
boot() { python3 eval/paired_bootstrap.py --a reports/judge_prose_$1.json --b reports/judge_prose_$2.json | tee -a $R; }
# set: name split transcripts gold
Q12="q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000"
ALI="ali20 data/split_ali20.json data/alimeeting/transcripts runs/v2/ali-gold"
read_() { # tag dir main wcache port pp tg extra set...
  local T=$1 DIR=$2 MAIN=$3 WC=$4 PORT=$5 PP=$6 TG=$7 X=$8 PFX=$9 SP=${10} TR=${11} G=${12}
  [ -d runs/student/$PFX-$T ] || env PREFIX=$PFX SPLIT=$SP TR=$TR PP=$PP TG=$TG bash scripts/mfa_quick.sh $T $DIR $MAIN $WC 4096 3 $PORT "$DEPLOY4K $X" | tail -1 | tee -a $R
  [ -f reports/section_precision_$PFX-$T.json ] || python3 eval/section_precision.py --candidate runs/student/$PFX-$T --split $SP --transcripts $TR $J \
    --out reports/section_precision_$PFX-$T.json 2>&1 | tail -2 | tee -a $R
  [ -f reports/judge_prose_tx_$PFX-$T.json ] || python3 eval/judge_prose_tx.py --candidate runs/student/$PFX-$T $J --split $SP --transcripts $TR \
    --out reports/judge_prose_tx_$PFX-$T.json 2>&1 | tail -1 | tee -a $R
  local p=$(serve $T $DIR $MAIN $WC $PORT); grep -q failed logs/mfa_server_$T.log && { log "$T serve failed"; return; }
  conv nv-$PFX-$T-d500 runs/student/$PFX-$T $PORT $SP $G $PP $TG
  kill $p; wait $p 2>/dev/null; }
run_model() { # V dir port pp tg v1-main v1-wcache v1-q12-journals
  local V=$1 DIR=$2 PORT=$3 PP=$4 TG=$5 V1M=$6 V1W=$7 Q12V1=$8
  log "== ${V}v1 ali20 baseline (reading + dense500)"
  read_ ${V}v1 $DIR $V1M $V1W $PORT $PP $TG "" $ALI
  for A in C RC; do T=$V$A; [ -f runs/mobile/${T}_fused.tflite ] || continue
    X=""; [ $A = RC ] && X="--notes-per-window 8"
    for S in "$Q12" "$ALI"; do read PFX SP TR G <<< "$S"
      log "== $T $PFX reading + dense500"
      read_ $T $DIR runs/mobile/${T}_fused.tflite runs/mobile/$T.wcache $PORT $PP $TG "$X" $S
      Jr=runs/student/$PFX-${V}v1; [ $PFX = q12 ] && Jr=$Q12V1
      log "== $T $PFX conversion only on frozen v1 journals"
      p=$(serve $T $DIR runs/mobile/${T}_fused.tflite runs/mobile/$T.wcache $PORT)
      conv nv-conv-$PFX-$T-d500 $Jr $PORT $SP $G $PP $TG; kill $p; wait $p 2>/dev/null
      B=nv-$PFX-${V}v1-d500; [ $PFX = q12 ] && B=p0-$V-q12-dense500
      boot $B nv-conv-$PFX-$T-d500; boot $B nv-$PFX-$T-d500
    done
  done; }
run_model e4b /dev/shm/e4bfin.dir 9392 43 4.1 /dev/shm/e4b_fused.tflite /dev/shm/mfa/e4bv1.wcache runs/student/q12-e4b4k &
run_model e2b /dev/shm/e2bfin.dir 9393 34.6 7.0 /dev/shm/e2b_fused.tflite /dev/shm/mfa/e2bv1.wcache runs/student/q12-e2b4k &
wait
log "NIGHT V2C DONE"
