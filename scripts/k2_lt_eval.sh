#!/usr/bin/env bash
# K2 LiteRT-LM CPU evals: q12 for int4 QAT vs plain int4, then h38 for the QAT model.
set -uo pipefail
cd /home/luigi/meeting-summarizer; R=reports/k2_export.txt
S=/home/luigi/.claude/jobs/6312b033/tmp
until grep -q "K2 QAT DONE\|failed" $R 2>/dev/null; do sleep 60; done
bash $S/pack_k2.sh k2qat runs/lt/k2/k2-qat_q4b32_ekv4096.tflite | tee -a $R
nohup ~/.venvs/litertlm/bin/litert-lm serve --port 9379 > logs/lt_serve_k2.log 2>&1 & SP=$!
until curl -sf localhost:9379/v1/models >/dev/null; do sleep 5; done
export TOKENIZER=runs/sft/k2-dpo-big/lora/epoch0
D="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096"
sed -e 's#^SPLIT=.*#SPLIT=data/split_rt_quick12.json; TRANSCRIPTS=data/v2/transcripts; GOLD=runs/v2/w4000; PREFIX=q12#' \
  scripts/lt_eval_ctx.sh > logs/lt_eval_q12.sh
for m in k2qat k2q4; do DEPLOY="$D" PARALLEL=4 bash logs/lt_eval_q12.sh k2-$m-lt "$m,cpu,4096" 2>&1 | tee -a $R; done
DEPLOY="$D" PARALLEL=4 bash scripts/lt_eval_ctx.sh k2-qat-lt "k2qat,cpu,4096" 2>&1 | tee -a $R
kill $SP; echo "K2 LT EVAL DONE $(date)" | tee -a $R
