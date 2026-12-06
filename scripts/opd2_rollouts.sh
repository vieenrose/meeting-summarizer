#!/usr/bin/env bash
# OPD round 2 (2026-10-16): on-policy rollouts of the round-1 OPD students on 30 NEW train sessions
# (data/split_opd2_{ms,ali,ivod}.json: seeded, disjoint from round 1 and from every held-out split), prompts dumped.
# E2B starts now; E4B once the e2bRC2 eval lane frees CPU (32 cores shared with scripts/rc2_now.sh).
set -uo pipefail
cd /home/luigi/meeting-summarizer
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
A="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096 --notes-per-window 8 --dump-prompts"
lane() { # tag dir port pp tg threads
  local T=$1 DIR=$2 PORT=$3 PP=$4 TG=$5 TH=$6
  python3 eval/mfa_server.py --dir $DIR --main runs/mobile/${T}_fused.tflite --fused --weight-cache runs/mobile/$T.wcache \
    --ctx 4096 --workers 3 --threads $TH --port $PORT --log-prefix logs/mfa_opd2$T > logs/mfa_server_opd2$T.log 2>&1 & local SP=$!
  until grep -qE "ready|failed" logs/mfa_server_opd2$T.log; do sleep 3; done
  grep -q failed logs/mfa_server_opd2$T.log && { echo "$T serve failed"; return 1; }
  for d in "ms data/moneyshow/transcripts" "ali data/alimeeting/transcripts" "ivod data/v2/transcripts"; do
    read D TR <<< "$d"
    python3 eval/realtime_agent.py --url http://127.0.0.1:$PORT/v1 --model "$T,cpu,4096" --parallel 3 --split data/split_opd2_$D.json \
      --transcripts $TR --phone-pp $PP --phone-tg $TG --out runs/student/opd2-$D-$T $A 2>&1 | grep -vi warn | tail -1
  done
  kill $SP; wait $SP 2>/dev/null
  echo "ROLLOUT DONE $T"; }
lane e2bOPD /dev/shm/e2bfin.dir 9430 34.6 7.0 4 &
P1=$!
until grep -q "LANE DONE e2bRC2" reports/night_r3.txt; do sleep 120; done
lane e4bOPD /dev/shm/e4bfin.dir 9431 43 4.1 6 &
P2=$!
wait $P1; wait $P2
echo "OPD2 ROLLOUTS DONE"
