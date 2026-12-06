#!/usr/bin/env bash
# 2026-11-07 Spark-X2.6-1.7B official Q4_K_M on Galaxy A53 (via training-machine): one real IVOD session, 500F. Records VmHWM and speed. Usage: a53_spark.sh <session id> <tag> [extra server args]
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
SID=$1; TAG=$2; shift 2; X="$*"; DIR=/data/local/tmp/lfm3; A="adb -s R5CT218MKRA"; H=user@training-machine; R=reports/a53_spark.txt
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
cat > $CLAUDE_JOB_DIR/tmp/a53_srv.sh <<EOS
cd $DIR
./llama-server -m Spark-X2.6-1.7B-Q4_K_M.gguf --jinja -c 98304 --no-context-shift --reasoning off -t 4 --port 8080 --host 127.0.0.1 --no-warmup -b 2048 -ub 512 $X > spark_$TAG.log 2>&1 &
P=\$!; echo \$P > spark_$TAG.pid; rm -f spark_$TAG.hwm
while kill -0 \$P 2>/dev/null; do grep -E 'VmHWM|VmRSS' /proc/\$P/status | tr -s ' \t' ' ' | tr '\n' ' ' >> spark_$TAG.hwm; echo " \$(date +%s)" >> spark_$TAG.hwm; sleep 15; done
EOS
scp -q $CLAUDE_JOB_DIR/tmp/a53_srv.sh $H:/tmp/a53_srv.sh
ssh $H "$A push /tmp/a53_srv.sh $DIR/spark_srv.sh >/dev/null; $A forward tcp:18080 tcp:8080; $A shell 'setsid nohup sh $DIR/spark_srv.sh > /dev/null 2>&1 < /dev/null &'" 
ssh -N -L 18080:127.0.0.1:18080 $H & T=$!
trap "kill $T" EXIT
until curl -sf localhost:18080/v1/models >/dev/null; do sleep 5; done; log "$TAG server up, avail $(ssh $H "$A shell grep MemAvailable /proc/meminfo" | tr -s ' ')"
python3 -c "import json;json.dump({'heldout':['$SID']},open('$CLAUDE_JOB_DIR/tmp/a53_$TAG.json','w'))"
python3 eval/onepass_summary.py --url http://127.0.0.1:18080/v1 --model spark --prose500f --max-tokens 1000 --seed 1 --split $CLAUDE_JOB_DIR/tmp/a53_$TAG.json --transcripts data/v2/transcripts --out runs/student/a53-$TAG > logs/a53/$TAG.out 2>&1; log "$TAG client exit $?"
ssh $H "$A shell 'grep -aE \"prompt eval time|  eval time\" $DIR/spark_$TAG.log | tail -n 2; tail -n 1 $DIR/spark_$TAG.hwm; grep -aE \"KV buffer|failed|error\" $DIR/spark_$TAG.log | head -n 4; kill \$(cat $DIR/spark_$TAG.pid)'" 2>&1 | cut -c1-190 | tee -a $R
log "$TAG A53 END"
