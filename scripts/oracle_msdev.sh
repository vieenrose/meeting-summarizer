#!/usr/bin/env bash
# Ceiling: dense500 conversion (E4B v1 engine, port 9394) of the Haiku-guided oracle reading of MS-dev, scored like Phase 0.
set -uo pipefail
cd /home/luigi/meeting-summarizer; R=reports/night_v2.txt
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
J="--judge-url http://127.0.0.1:8700/v1 --judge-model judge"; REC="--rec runs/v2/ms-gold-rec-dev"; GOLD=runs/v2/ms-gold-dev
log() { echo "$(date +%H:%M) $*" | tee -a $R; }
until [ $(ls runs/teacher/haiku-v5c8-msdev-oracle | wc -l) -ge 10 ] && ! pgrep -f "[h]aiku_reader.py" >/dev/null; do sleep 30; done
JR=runs/teacher/haiku-v5c8-msdev-oracle
python3 eval/judge_prose_tx.py --candidate $JR $J --split data/split_msdev.json --transcripts data/moneyshow/transcripts \
  --out reports/judge_prose_tx_msdev-oracle.json 2>&1 | tail -1 | tee -a $R
log "== oracle (Haiku guided reading of MS-dev) dense500 via E4B v1 engine"
nohup python3 eval/mfa_server.py --dir /dev/shm/e4bfin.dir --main /dev/shm/e4b_fused.tflite --fused --weight-cache /dev/shm/mfa/e4bv1.wcache \
  --ctx 4096 --workers 2 --threads 8 --port 9394 --log-prefix logs/mfa_oracle > logs/mfa_server_oracle.log 2>&1 & SP=$!
until grep -qE "ready|failed" logs/mfa_server_oracle.log; do sleep 3; done
grep -q failed logs/mfa_server_oracle.log && { log "oracle serve failed"; exit 1; }
t=nv-oracle-msdev-d500; o=runs/convert/$t
python3 distill/convert_targets.py --journals $JR --only data/split_msdev.json --urls http://127.0.0.1:9394/v1 --model x --parallel 2 \
  --max-journal-chars 3900 --segment-min 20 --dense-list 500 --out $o > logs/$t.log 2>&1
kill $SP; wait $SP 2>/dev/null
{ python3 eval/prose_dir.py $o $JR runs/student/$t $t
  python3 eval/judge_prose.py --units --candidate runs/student/$t $J --split data/split_msdev.json --gold $GOLD --out reports/judge_prose_$t.json 2>&1 | tail -1
  python3 eval/summary_metrics.py --report reports/judge_prose_$t.json $REC --journals $JR --convert $o --phone-pp 43 --phone-tg 4.1; } > logs/$t.res 2>&1
cat logs/$t.res >> $R
python3 eval/paired_bootstrap.py --a reports/judge_prose_p0-e4b-msdev-dense500.json --b reports/judge_prose_$t.json $REC | tee -a $R
log "ORACLE DONE"
