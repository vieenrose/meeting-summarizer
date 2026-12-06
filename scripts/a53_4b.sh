#!/usr/bin/env bash
# 2026-11-12 4B student candidates on the Galaxy A53 (via training-machine): one real IVOD session, one-pass RD (grammar + plan), CPU 4 threads.
# Records prefill / decode speed and VmHWM. Usage: a53_4b.sh SID "TAG GGUF_PATH" ...   (sequential; a model that fails to load is skipped)
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub RD_SENT_CHARS=36 RD_LEN_A=800 RD_LEN_B=500
SID=$1; shift; DIR=/data/local/tmp/lfm3; A="adb -s R5CT218MKRA"; H=user@training-machine; R=reports/a53_4b.txt; TMP=$CLAUDE_JOB_DIR/tmp; mkdir -p logs/a53
log() { echo "$(date +%m-%d\ %H:%M) $*" >> $R; }
python3 -c "import json;json.dump({'heldout':['$SID']},open('$TMP/a53_4b.json','w'))"
ssh -N -L 18081:127.0.0.1:18081 $H & T=$!
trap "kill $T" EXIT
for X in "$@"; do read TAG M <<< "$X"; F=$(basename $M)
  ssh $H "$A shell ls $DIR/$F" >/dev/null 2>&1 || { scp -q $M $H:/tmp/$F && ssh $H "$A push /tmp/$F $DIR/$F >/dev/null; rm -f /tmp/$F"; }
  cat > $TMP/a53_srv_$TAG.sh <<EOS
cd $DIR
./llama-server -m $F --jinja -c 65536 --no-context-shift --reasoning off -t 4 --port 8081 --host 127.0.0.1 --no-warmup -b 2048 -ub 512 > c4b_$TAG.log 2>&1 &
P=\$!; echo \$P > c4b_$TAG.pid; rm -f c4b_$TAG.hwm
while kill -0 \$P 2>/dev/null; do grep -E 'VmHWM|VmRSS' /proc/\$P/status | tr -s ' \t' ' ' | tr '\n' ' ' >> c4b_$TAG.hwm; echo " \$(date +%s)" >> c4b_$TAG.hwm; sleep 15; done
EOS
  scp -q $TMP/a53_srv_$TAG.sh $H:/tmp/a53_srv_$TAG.sh
  ssh $H "$A push /tmp/a53_srv_$TAG.sh $DIR/c4b_srv_$TAG.sh >/dev/null; $A forward tcp:18081 tcp:8081; $A shell 'setsid nohup sh $DIR/c4b_srv_$TAG.sh > /dev/null 2>&1 < /dev/null &'"
  UP=0; for i in $(seq 120); do curl -sf localhost:18081/v1/models >/dev/null && { UP=1; break; }; sleep 5; done
  if [ $UP = 0 ]; then log "$TAG server did not come up: $(ssh $H "$A shell 'tail -n 3 $DIR/c4b_$TAG.log; kill \$(cat $DIR/c4b_$TAG.pid) 2>/dev/null'" | tr '\n' ' ' | cut -c1-300)"; continue; fi
  log "$TAG server up, $(ssh $H "$A shell grep MemAvailable /proc/meminfo" | tr -s ' ')"
  python3 eval/onepass_summary.py --url http://127.0.0.1:18081/v1 --model m --prose-rd --rd-plan --rd-grammar --max-tokens 3000 --parallel 1 --seed 1 --split $TMP/a53_4b.json --transcripts data/v2/transcripts --out runs/student/a53-c4b-$TAG > logs/a53/c4b_$TAG.out 2>&1; log "$TAG client exit $?"
  ssh $H "$A shell 'grep -aE \"prompt eval time|  eval time\" $DIR/c4b_$TAG.log | tail -n 2; tail -n 1 $DIR/c4b_$TAG.hwm; grep -aE \"KV buffer|failed|error\" $DIR/c4b_$TAG.log | head -n 4; kill \$(cat $DIR/c4b_$TAG.pid)'" 2>&1 | cut -c1-190 >> $R
  sleep 20
done
log "A53 4B DONE"
