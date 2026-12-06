#!/usr/bin/env bash
# Isolate LiteRT vs quantization: q12 eval of arm a exported f32 (no quantization), through the proxy.
set -uo pipefail
cd /home/luigi/meeting-summarizer; R=reports/g3_270m.txt
echo "== a f32 LiteRT (no quant) $(date)" | tee -a $R
nohup ~/.venvs/litertlm/bin/litert-lm serve --port 9379 > logs/lt_serve_g3a32.log 2>&1 & SP=$!
until curl -sf localhost:9379/v1/models >/dev/null; do sleep 5; kill -0 $SP || { echo "serve died" | tee -a $R; exit 1; }; done
DEPLOY="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096" \
  PARALLEL=4 bash logs/lt_eval_q12.sh g3-270m-a32-lt "g3a32,cpu,4096" 2>&1 | tee -a $R
kill $SP; echo "F32 DONE $(date)" | tee -a $R
