#!/usr/bin/env bash
# Round 3: on-policy rollouts of the RC students on train sessions (MS 12, Ali 10, IVOD 8), exact prompts dumped.
set -uo pipefail
cd /home/luigi/meeting-summarizer
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
A="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096 --notes-per-window 8 --dump-prompts"
lane() { # tag dir port pp tg
  local T=$1 DIR=$2 PORT=$3 PP=$4 TG=$5
  python3 eval/mfa_server.py --dir $DIR --main runs/mobile/${T}_fused.tflite --fused --weight-cache runs/mobile/$T.wcache \
    --ctx 4096 --workers 3 --threads 5 --port $PORT --log-prefix logs/mfa_opd$T > logs/mfa_server_opd$T.log 2>&1 & local SP=$!
  until grep -qE "ready|failed" logs/mfa_server_opd$T.log; do sleep 3; done
  grep -q failed logs/mfa_server_opd$T.log && { echo "$T serve failed"; return 1; }
  for d in "ms data/moneyshow/transcripts" "ali data/alimeeting/transcripts" "ivod data/v2/transcripts"; do
    read D TR <<< "$d"
    python3 eval/realtime_agent.py --url http://127.0.0.1:$PORT/v1 --model "$T,cpu,4096" --parallel 3 --split data/split_opd_$D.json \
      --transcripts $TR --phone-pp $PP --phone-tg $TG --out runs/student/opd-$D-$T $A 2>&1 | grep -vi warn | tail -1
  done
  kill $SP; wait $SP 2>/dev/null
  echo "ROLLOUT DONE $T"; }
lane e4bRC /dev/shm/e4bfin.dir 9420 43 4.1 &
P1=$!
lane e2bRC /dev/shm/e2bfin.dir 9421 34.6 7.0 &
P2=$!
wait $P1; wait $P2
echo "OPD ROLLOUTS DONE"
