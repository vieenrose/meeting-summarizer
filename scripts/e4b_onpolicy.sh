#!/usr/bin/env bash
# E4B v8s reads 40 training sessions on the forked engine (4k, CPU, deployment settings); the judge then
# checks every note against the transcript. Output: runs/student/onp-e4bv8s, reports/judge_prose_tx_notes-onp-e4bv8s.json
set -uo pipefail
cd /home/luigi/meeting-summarizer
T=v8s; PORT=9392; W=4; CTX=4096
DEPLOY4K="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096"
out=runs/student/onp-e4b$T
python3 eval/mfa_server.py --dir /dev/shm/e4bfin.dir --main /dev/shm/e4b_${T}_fused.tflite --fused --weight-cache /dev/shm/mfa/e4b_$T.wcache \
  --ctx $CTX --workers $W --threads 8 --port $PORT --log-prefix logs/mfaonp_$T > logs/mfaonp_server_$T.log 2>&1 &
SP=$!
until grep -qE "ready|failed" logs/mfaonp_server_$T.log; do sleep 3; done
python3 eval/realtime_agent.py --url http://127.0.0.1:$PORT/v1 --model "onp-$T,cpu,$CTX" --parallel $W --split data/split_onpolicy40.json \
  --transcripts data/v2/transcripts --phone-pp 34.6 --phone-tg 7.0 --out $out $DEPLOY4K 2>&1 | grep -v -i warn | tail -n 3
kill $SP; sleep 2
echo "READ DONE onp"
python3 - <<'P'
import glob, json, os
src = 'runs/student/onp-e4bv8s'; dst = 'runs/student/notes-onp-e4bv8s'
os.makedirs(dst, exist_ok=True)
for f in glob.glob(f'{src}/*.json'):
    r = json.load(open(f))
    if 'notes' not in r: continue
    prose = ''.join(n['text'].rstrip('。') + f" [{n['ts']}]。" for n in r['notes'])
    json.dump({'notes': r['notes'], 'prose': prose}, open(f'{dst}/{os.path.basename(f)}', 'w'), ensure_ascii=False)
P
until curl -sf localhost:8700/v1/models >/dev/null; do sleep 10; done
python3 eval/judge_prose_tx.py --candidate runs/student/notes-onp-e4bv8s --judge-url http://127.0.0.1:8700/v1 --judge-model judge --parallel 16 \
  --split data/split_onpolicy40.json --transcripts data/v2/transcripts --out reports/judge_prose_tx_notes-onp-e4bv8s.json 2>&1 | tail -1
echo "ONPOLICY DONE"
