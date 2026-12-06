#!/usr/bin/env bash
# Re-read q12 with the g3a8 (LiteRT q8, no QAT) model through eval/litert_proxy.py (stop + max_tokens honoured).
set -uo pipefail
cd /home/luigi/meeting-summarizer
nohup ~/.venvs/litertlm/bin/litert-lm serve --port 9379 > logs/lt_serve_g3a8p.log 2>&1 & SP=$!
until curl -sf localhost:9379/v1/models >/dev/null; do sleep 5; kill -0 $SP || { echo "serve died"; exit 1; }; done
python3 eval/litert_proxy.py --upstream http://127.0.0.1:9379 --port 9383 --tokenizer google/gemma-3-270m-it > logs/lt_proxy.log 2>&1 & PXY=$!
until curl -sf localhost:9383/v1/models >/dev/null; do sleep 3; done
python3 eval/realtime_agent.py --url http://127.0.0.1:9383/v1 --model "g3a8,cpu,4096" --parallel 4 --split data/split_rt_quick12.json \
  --transcripts data/v2/transcripts --phone-pp 34.6 --phone-tg 7.0 --out runs/student/q12-g3-270m-a8p-lt \
  --harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096 \
  2>&1 | grep -v -i warn | tail -n 4
kill $PXY $SP
echo "READ DONE $(date)"
