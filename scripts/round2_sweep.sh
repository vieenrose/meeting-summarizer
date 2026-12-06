#!/usr/bin/env bash
# Round 2 (reports/round2_plan_2026-10-14.md): dense-list cap sweep, conversion only, frozen RC journals, MS-dev.
set -uo pipefail
cd /home/luigi/meeting-summarizer; R=reports/round2.txt
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
J="--judge-url http://127.0.0.1:8700/v1 --judge-model judge"; REC="--rec runs/v2/ms-gold-rec-dev"; GOLD=runs/v2/ms-gold-dev
log() { echo "$(date +%H:%M) $*" | tee -a $R; }
# wait for night_v2e's e4bRC end-to-end conversion (same engine, port 9392) to finish
until grep -q "NIGHT V2 DONE\|nv-msdev-e4bRC-d500.*CI95" reports/night_v2.txt; do sleep 60; done
run() { # model dir fused wcache journals pp tg
  local M=$1 DIR=$2 FUSED=$3 WC=$4 JR=$5 PP=$6 TG=$7 BASE=${8:-nv-msdev-${1}RC-d500}
  nohup python3 eval/mfa_server.py --dir $DIR --main $FUSED --fused --weight-cache $WC --ctx 4096 --workers 3 --threads 8 \
    --port 9395 --log-prefix logs/mfa_r2$M > logs/mfa_server_r2$M.log 2>&1 & SP=$!
  until grep -qE "ready|failed" logs/mfa_server_r2$M.log; do sleep 3; done
  grep -q failed logs/mfa_server_r2$M.log && { log "$M serve failed"; return 1; }
  log "== $M round-2 cap sweep on $JR"
  for arm in "S2 --list-cap 30 --list-frac 1.0" "S5 --list-cap 30 --list-frac 1.0 --no-overview" "S3 --list-cap 20 --list-frac 0.8" "S4 --segment-min 10 --list-cap 12 --list-frac 1.0"; do
    read A FL <<< "$arm"; t=r2-$M-$A; o=runs/convert/$t
    SEG="--segment-min 20"; [[ "$FL" == *segment-min* ]] && SEG=""
    python3 distill/convert_targets.py --journals $JR --only data/split_msdev.json --urls http://127.0.0.1:9395/v1 --model x --parallel 3 \
      --max-journal-chars 3900 $SEG --dense-list 500 $FL --out $o > logs/$t.log 2>&1; rc=$?
    n=$(ls $o/*.json 2>/dev/null | wc -l); [ $rc = 0 ] && [ $n = 10 ] || log "$t: convert rc=$rc files=$n (see logs/$t.log)"
    log "$t max_tokens hits: $(grep -c '"finish_reason": "length"' logs/mfa_r2${M}*.jsonl 2>/dev/null | awk -F: '{s+=$NF} END{print s+0}')"
    { python3 eval/prose_dir.py $o $JR runs/student/$t $t
      python3 eval/judge_prose.py --units --candidate runs/student/$t $J --split data/split_msdev.json --gold $GOLD --out reports/judge_prose_$t.json 2>&1 | tail -1
      python3 eval/summary_metrics.py --report reports/judge_prose_$t.json $REC --journals $JR --convert $o --phone-pp $PP --phone-tg $TG
      python3 eval/judge_prose_notes.py --dir $o $J --out reports/judge_prose_notes_$t.json 2>&1 | tail -1
      python3 eval/paired_bootstrap.py --a reports/judge_prose_$BASE.json --b reports/judge_prose_$t.json $REC; } > logs/$t.res 2>&1
    cat logs/$t.res >> $R
  done
  kill $SP; wait $SP 2>/dev/null; }
run e4b /dev/shm/e4bfin.dir runs/mobile/e4bRC_fused.tflite runs/mobile/e4bRC.wcache runs/student/msdev-e4bRC 43 4.1
# oracle journals through the E4B RC engine at cap 30 (reader gap vs converter gap)
ORC=runs/teacher/haiku-v5c8-msdev-oracle
nohup python3 eval/mfa_server.py --dir /dev/shm/e4bfin.dir --main runs/mobile/e4bRC_fused.tflite --fused --weight-cache runs/mobile/e4bRC.wcache --ctx 4096 --workers 3 --threads 8 \
  --port 9395 --log-prefix logs/mfa_r2orc > logs/mfa_server_r2orc.log 2>&1 & SP=$!
until grep -qE "ready|failed" logs/mfa_server_r2orc.log; do sleep 3; done
t=r2-oracle-S2; o=runs/convert/$t
python3 distill/convert_targets.py --journals $ORC --only data/split_msdev.json --urls http://127.0.0.1:9395/v1 --model x --parallel 3 \
  --max-journal-chars 3900 --segment-min 20 --dense-list 500 --list-cap 30 --list-frac 1.0 --out $o > logs/$t.log 2>&1
kill $SP; wait $SP 2>/dev/null
{ python3 eval/prose_dir.py $o $ORC runs/student/$t $t
  python3 eval/judge_prose.py --units --candidate runs/student/$t $J --split data/split_msdev.json --gold $GOLD --out reports/judge_prose_$t.json 2>&1 | tail -1
  python3 eval/summary_metrics.py --report reports/judge_prose_$t.json $REC --journals $ORC --convert $o --phone-pp 43 --phone-tg 4.1
  python3 eval/paired_bootstrap.py --a reports/judge_prose_nv-oracle-msdev-d500.json --b reports/judge_prose_$t.json $REC; } > logs/$t.res 2>&1
cat logs/$t.res >> $R
run e2b /dev/shm/e2bfin.dir runs/mobile/e2bRC_fused.tflite runs/mobile/e2bRC.wcache runs/student/msdev-e2bRC 34.6 7.0
log "ROUND2 SWEEP DONE"
