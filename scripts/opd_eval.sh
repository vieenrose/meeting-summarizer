#!/usr/bin/env bash
# Round 3: evaluate the OPD arms as soon as their engines exist (E2B now; E4B once night_v2c frees its CPU lane).
# Same lanes as night_r3.sh part B (which then skips finished sessions).
cd /home/luigi/meeting-summarizer; R=reports/opd_eval.txt; PY=~/.venvs/vllm/bin/python
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
J="--judge-url http://127.0.0.1:8700/v1 --judge-model judge"; REC="--rec runs/v2/ms-gold-rec-dev"
S5="--list-cap 30 --list-frac 1.0 --no-overview"
DEPLOY4K="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096"
log() { echo "$(date +%H:%M) $*" | tee -a $R; }
judge_up() { until curl -sf localhost:8700/v1/models >/dev/null; do sleep 15; done; }
judge_start() { nohup ~/.venvs/cu13/bin/python -m vllm.entrypoints.openai.api_server --model bahadirakdemir/gemma-4-31B-it-text-fp8 \
  --served-model-name judge --tensor-parallel-size 2 --max-model-len 24000 --gpu-memory-utilization 0.85 --max-num-seqs 8 --port 8700 \
  > logs/judge_night_r3.log 2>&1 & judge_up; }
serve() { nohup python3 eval/mfa_server.py --dir $2 --main $3 --fused --weight-cache $4 --ctx 4096 --workers 3 --threads 8 --port $5 \
    --log-prefix logs/mfa_$1 > logs/mfa_server_$1.log 2>&1 & echo $!
  until grep -qE "ready|failed" logs/mfa_server_$1.log; do sleep 3; done; }
# set: prefix split transcripts gold goldflag
MS="msdev data/split_msdev.json data/moneyshow/transcripts runs/v2/ms-gold-dev --rec=runs/v2/ms-gold-rec-dev"
Q12="q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000 --gold=runs/v2/w4000"
ALI="ali20 data/split_ali20.json data/alimeeting/transcripts runs/v2/ali-gold --gold=runs/v2/ali-gold"
score() { # name journals split gold goldflag pp tg
  local t=$1 Jr=$2 SP=$3 G=$4 GF=$5 o=runs/convert/$1
  { python3 eval/prose_dir.py $o $Jr runs/student/$t $t
    python3 eval/judge_prose.py --units --candidate runs/student/$t $J --split $SP --gold $G --out reports/judge_prose_$t.json 2>&1 | tail -1
    python3 eval/summary_metrics.py --report reports/judge_prose_$t.json ${GF/=/ } --journals $Jr --convert $o --phone-pp $6 --phone-tg $7
    python3 eval/judge_prose_notes.py --dir $o $J --out reports/judge_prose_notes_$t.json 2>&1 | tail -1; } > logs/$t.res 2>&1
  cat logs/$t.res >> $R; }
s5() { # name journals port set... pp tg baseline-report
  local t=$1 Jr=$2 PORT=$3 PFX=$4 SP=$5 TR=$6 G=$7 GF=$8 PP=$9 TG=${10} B=${11}
  [ -d $Jr ] || { log "$t: no journals $Jr"; return; }
  python3 distill/convert_targets.py --journals $Jr --only $SP --urls http://127.0.0.1:$PORT/v1 --model x --parallel 3 \
    --max-journal-chars 3900 --segment-min 20 --dense-list 500 $S5 --out runs/convert/$t > logs/$t.log 2>&1; rc=$?
  n=$(ls runs/convert/$t/*.json 2>/dev/null | wc -l); [ $rc = 0 ] || log "$t: convert rc=$rc files=$n"
  score $t $Jr $SP $G "$GF" $PP $TG
  python3 eval/judge_prose_tx.py --candidate runs/student/$t $J --split $SP --transcripts $TR --out reports/judge_prose_tx_$t.json 2>&1 | tail -1 | tee -a $R
  [ -f reports/judge_prose_$B.json ] && python3 eval/paired_bootstrap.py --a reports/judge_prose_$B.json --b reports/judge_prose_$t.json \
    $([ $PFX = msdev ] && echo $REC) | tee -a $R; }

laneB() { # V arm dir port pp tg
  local V=$1 T=$1$2 DIR=$3 PORT=$4 PP=$5 TG=$6
  [ -f runs/mobile/${T}_fused.tflite ] || { log "$T: no engine"; return; }
  for S in "$MS" "$Q12" "$ALI"; do read PFX SP TR G GF <<< "$S"
    log "== $T $PFX reading"
    env PREFIX=$PFX SPLIT=$SP TR=$TR PP=$PP TG=$TG bash scripts/mfa_quick.sh $T $DIR runs/mobile/${T}_fused.tflite runs/mobile/$T.wcache 4096 3 $PORT "$DEPLOY4K --notes-per-window 8" | tail -1 | tee -a $R
    python3 eval/judge_prose_tx.py --candidate runs/student/$PFX-$T $J --split $SP --transcripts $TR --out reports/judge_prose_tx_$PFX-$T.json 2>&1 | tail -1 | tee -a $R
    local p=$(serve $T $DIR runs/mobile/${T}_fused.tflite runs/mobile/$T.wcache $PORT); grep -q failed logs/mfa_server_$T.log && { log "$T serve failed"; return; }
    B=s5-$PFX-${V}RC; [ $PFX = msdev ] && B=r2-$V-S5
    s5 s5-$PFX-$T runs/student/$PFX-$T $PORT $S $PP $TG $B
    kill $p; wait $p 2>/dev/null
  done
  log "LANE DONE $T"; }
judge_up
laneB e2b OPD /dev/shm/e2bfin.dir 9398 34.6 7.0 &
P2=$!
until grep -q "NIGHT V2C DONE" reports/night_v2.txt; do sleep 300; done
laneB e4b OPD /dev/shm/e4bfin.dir 9399 43 4.1
wait $P2
log "OPD EVAL DONE"
