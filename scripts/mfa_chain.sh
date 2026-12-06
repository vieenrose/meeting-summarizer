#!/usr/bin/env bash
# E4B mobile final through mfa_engine at 4k: fused graph (running), then prose/titles, then the
# unfused graph as reference (same engine, same server, same harness).
set -uo pipefail
cd /home/luigi/meeting-summarizer
DEPLOY4K="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096"
serve() {  # $1 = extra engine args, $2 = cache, $3 = log tag
  pkill -f "eval/mfa_server.py --dir" ; sleep 3; pkill -f "mfa_engine --serve --dir"; sleep 2
  nohup python3 eval/mfa_server.py --dir /dev/shm/e4bfin.dir $1 --weight-cache $2 --ctx 4096 --workers 4 --threads 8 \
    --port 9379 --log-prefix logs/mfa_$3 > logs/mfa_server_$3.log 2>&1 &
  until grep -qE "ready|failed" logs/mfa_server_$3.log; do sleep 3; done
}
while pgrep -f "lt_eval_ctx.sh e4bfused-c4k-mfa" >/dev/null; do sleep 60; done
MAXJ=3900 bash scripts/lt_prose_titles_c.sh e4bfused-c4k-mfa "e4bfused,cpu,4096"
echo "FUSED DONE"
serve "" /dev/shm/mfa/e4b_orig.wcache e4bo
PARALLEL=4 DEPLOY="$DEPLOY4K" bash scripts/lt_eval_ctx.sh e4borig-c4k-mfa "e4borig,cpu,4096"
MAXJ=3900 bash scripts/lt_prose_titles_c.sh e4borig-c4k-mfa "e4borig,cpu,4096"
echo "CHAIN DONE"
