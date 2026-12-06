#!/usr/bin/env bash
# Gemma-3-270M arm a, LiteRT int8 (no QAT): pack and q12 eval at 4k.
set -uo pipefail
cd /home/luigi/meeting-summarizer
R=reports/g3_270m.txt
while pgrep -f "scripts/g3_270m_qat2.sh" >/dev/null; do sleep 30; done
tfl=$(ls runs/lt/g3-270m-a/*q8*.tflite | head -1); echo "== a q8 LiteRT $tfl" | tee -a $R
bash /home/luigi/.claude/jobs/6312b033/tmp/pack.sh g3a8 $tfl runs/sft/g3-270m-a/lora/epoch1 || { echo "a8 pack failed" | tee -a $R; exit 1; }
ls -la /dev/shm/g3pack-g3a8/m.litertlm | tee -a $R
nohup ~/.venvs/litertlm/bin/litert-lm serve --port 9379 > logs/lt_serve_g3a8.log 2>&1 & SP=$!
until curl -sf localhost:9379/v1/models >/dev/null; do sleep 5; kill -0 $SP || { echo "serve died" | tee -a $R; exit 1; }; done
DEPLOY="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096" \
  PARALLEL=4 bash logs/lt_eval_q12.sh g3-270m-a8-lt "g3a8,cpu,4096" 2>&1 | tee -a $R
kill $SP
echo "G3 Q8 DONE $(date)" | tee -a $R
