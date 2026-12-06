#!/usr/bin/env bash
# Teacher ceiling on the 13 quick-eval sessions: Qwen3.8-27B (NInfer, one per GPU) with the teacher's own
# DEPLOY5 settings (8k ctx), then the same judge/scripts as the student quick eval.
set -uo pipefail
cd /home/luigi/meeting-summarizer
OUT=runs/student/q12-teacher
DEPLOY5="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --restart-journal-tokens 2500 --ctx 8192"
ART=~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer
pkill -f "[s]erved-model-name judge"; sleep 25
srv=()
for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g ~/ninfer/build/apps/ninfer-serve $ART --host 127.0.0.1 --port 812$g --max-context 32768 \
    --kv-capacity auto --max-concurrency 4 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 \
    > logs/ninfer_q12_$g.log 2>&1 &
  srv+=($!)
done
for g in 0 1; do until curl -sf localhost:812$g/v1/models >/dev/null; do sleep 5; done; done
mapfile -t S < <(python3 -c "import json; print('\n'.join(json.load(open('data/split_rt_quick12.json'))['heldout']))")
half=$(( (${#S[@]} + 1) / 2 )); ag=()
for g in 0 1; do
  if [ $g = 0 ]; then part=("${S[@]:0:$half}"); else part=("${S[@]:$half}"); fi
  python3 eval/realtime_agent.py --url http://127.0.0.1:812$g/v1 --model q38 --parallel 4 \
    --transcripts data/v2/transcripts $DEPLOY5 --only "${part[@]}" --out $OUT > logs/teacher_q12_$g.log 2>&1 &
  ag+=($!)
done
wait "${ag[@]}"
kill "${srv[@]}"; sleep 30
echo "TEACHER READ DONE $(ls $OUT | wc -l)"
nohup ~/.venvs/cu13/bin/python -m vllm.entrypoints.openai.api_server --model bahadirakdemir/gemma-4-31B-it-text-fp8 \
  --served-model-name judge --tensor-parallel-size 2 --max-model-len 24000 --gpu-memory-utilization 0.62 \
  --max-num-seqs 8 --port 8700 > logs/judge_8700.log 2>&1 &
until curl -sf localhost:8700/v1/models >/dev/null; do sleep 10; done
J="--judge-url http://127.0.0.1:8700/v1"; SPLIT=data/split_rt_quick12.json; TR=data/v2/transcripts; tag=q12-teacher
python3 eval/section_precision.py --candidate $OUT --split $SPLIT --transcripts $TR $J --out reports/section_precision_$tag.json 2>&1 | tail -2
python3 eval/judge_prose_tx.py --candidate $OUT $J --split $SPLIT --transcripts $TR --out reports/judge_prose_tx_$tag.json 2>&1 | tail -1
python3 eval/judge_prose.py --candidate $OUT $J --gold runs/v2/w4000 --out reports/judge_prose_$tag.json 2>&1 | tail -1
python3 eval/minutes_report.py --run $tag --gold runs/v2/w4000 2>&1 | tail -3
echo "TEACHER Q12 DONE"
