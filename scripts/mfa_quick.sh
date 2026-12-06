#!/usr/bin/env bash
# Quick accuracy eval (12 of the 38 held-out sessions) of a model on the forked engine.
# usage: mfa_quick.sh <tag> <unpack dir> <fused tflite> <wcache> <ctx> <workers> <port> "<deploy args>"
set -uo pipefail
cd /home/luigi/meeting-summarizer
tag=$1; DIR=$2; MAIN=$3; WC=$4; CTX=$5; W=$6; PORT=$7; DEPLOY=$8
SPLIT=${SPLIT:-data/split_rt_quick12.json}; TR=${TR:-data/v2/transcripts}
out=runs/student/${PREFIX:-q12}-$tag
nohup python3 eval/mfa_server.py --dir $DIR --main $MAIN --fused --weight-cache $WC --ctx $CTX --workers $W --threads 8 \
  --port $PORT --log-prefix logs/mfaq_$tag > logs/mfaq_server_$tag.log 2>&1 &
SP=$!
until grep -qE "ready|failed" logs/mfaq_server_$tag.log; do sleep 3; done
python3 eval/realtime_agent.py --url http://127.0.0.1:$PORT/v1 --model "$tag,cpu,$CTX" --parallel $W --split $SPLIT --transcripts $TR \
  --phone-pp ${PP:-34.6} --phone-tg ${TG:-7.0} --out $out $DEPLOY 2>&1 | grep -v -i warn | tail -n 3
kill $SP; sleep 2; pkill -f "[m]faq_$tag"
echo "READ DONE $tag"
