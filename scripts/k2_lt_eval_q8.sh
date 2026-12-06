#!/usr/bin/env bash
# h38 of the K2 int8 LiteRT file (does int8 close the int4 gap?).
set -uo pipefail
cd /home/luigi/meeting-summarizer; R=reports/k2_export.txt
S=/home/luigi/.claude/jobs/6312b033/tmp
bash $S/pack_k2.sh k2q8 runs/lt/k2/k2_q8_ekv4096.tflite | tee -a $R
nohup ~/.venvs/litertlm/bin/litert-lm serve --port 9379 > logs/lt_serve_k2.log 2>&1 & SP=$!
until curl -sf localhost:9379/v1/models >/dev/null; do sleep 5; done
export TOKENIZER=runs/sft/k2-dpo-big/lora/epoch0
D="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096"
DEPLOY="$D" PARALLEL=4 bash scripts/lt_eval_ctx.sh k2-q8-lt "k2q8,cpu,4096" 2>&1 | tee -a $R
kill $SP; echo "K2 Q8 EVAL DONE $(date)" | tee -a $R
