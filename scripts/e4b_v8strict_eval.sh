#!/usr/bin/env bash
# suite de e4b_v8strict.sh après la fusion (éval rapide 4k + juge)
set -uo pipefail
cd /home/luigi/meeting-summarizer
T=v8s
DEPLOY4K="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096"
bash scripts/mfa_quick.sh e4b$T /dev/shm/e4bfin.dir /dev/shm/e4b_${T}_fused.tflite /dev/shm/mfa/e4b_$T.wcache 4096 4 9391 "$DEPLOY4K"
until curl -sf localhost:8700/v1/models >/dev/null; do sleep 10; done
tag=q12-e4b$T; out=runs/student/$tag; J="--judge-url http://127.0.0.1:8700/v1"
python3 eval/section_precision.py --candidate $out --split data/split_rt_quick12.json --transcripts data/v2/transcripts $J --out reports/section_precision_$tag.json 2>&1 | tail -2
python3 eval/judge_prose_tx.py --candidate $out $J --judge-model judge --split data/split_rt_quick12.json --transcripts data/v2/transcripts --out reports/judge_prose_tx_$tag.json 2>&1 | tail -1
python3 eval/judge_prose.py --candidate $out $J --judge-model judge --gold runs/v2/w4000 --out reports/judge_prose_$tag.json 2>&1 | tail -1
python3 eval/minutes_report.py --run $tag --gold runs/v2/w4000 2>&1 | tail -4
echo "E4B V8 DONE"
