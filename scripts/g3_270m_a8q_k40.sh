#!/usr/bin/env bash
# a8q (LiteRT q8 QAT) q12 eval with llama-server sampling defaults (top_k 40, top_p 0.95).
set -uo pipefail
cd /home/luigi/meeting-summarizer; R=reports/g3_270m.txt
echo "== a8q LiteRT, top_k 40 top_p 0.95 $(date)" | tee -a $R
nohup ~/.venvs/litertlm/bin/litert-lm serve --port 9379 > logs/lt_serve_g3a8q.log 2>&1 & SP=$!
until curl -sf localhost:9379/v1/models >/dev/null; do sleep 5; kill -0 $SP || { echo "serve died" | tee -a $R; exit 1; }; done
DEPLOY="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096" \
  PROXY_ARGS=--llama-defaults PARALLEL=4 bash logs/lt_eval_q12.sh g3-270m-a8q-k40-lt "g3a8q,cpu,4096" 2>&1 | tee -a $R
kill $SP; echo "K40 DONE $(date)" | tee -a $R
