#!/usr/bin/env bash
# Moneyshow corpus (summary_261007, 77 EBC 理財達人秀 episodes) -> agent SFT rows, same chain as v8strict:
#  1. teacher traces (Qwen3.8-27B, NInfer, one per GPU, --harness v5) on all 77 episodes
#     (the 14 held-out traces serve only as reference notes for evaluation, never as training rows)
#  2. judge every teacher note against its transcript (Gemma-4-31B)
#  3. rows from the 63 train episodes, turns with a contradicted or unsupported note masked
set -uo pipefail
# summarizer/ingest.py imports an upstream module absent here; the stub covers the text helpers used
export PYTHONPATH=${PYTHONPATH:-/tmp/claude-1001/-home-luigi-meeting-summarizer/6312b033-6664-4ef1-aef7-ef197e440822/scratchpad/stub}
cd /home/luigi/meeting-summarizer
R=reports/moneyshow.txt
PY=~/.venvs/vllm/bin/python
OUT=runs/teacher/rt-q38-v5-ms
TX=data/moneyshow/transcripts
DEPLOY5="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --restart-journal-tokens 2500 --ctx 8192"
ART=~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer
echo "start $(date)" | tee -a $R
mkdir -p $OUT
srv=()
for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g ~/ninfer/build/apps/ninfer-serve $ART --host 127.0.0.1 --port 812$g --max-context 32768 \
    --kv-capacity auto --max-concurrency 4 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 \
    > logs/ninfer_ms_$g.log 2>&1 &
  srv+=($!)
done
for g in 0 1; do until curl -sf localhost:812$g/v1/models >/dev/null; do sleep 5; done; done
mapfile -t S < <(python3 -c "import json; d=json.load(open('data/split_moneyshow.json')); print('\n'.join(d['train']+d['heldout']))")
half=$(( ${#S[@]} / 2 )); ag=()
for g in 0 1; do
  if [ $g = 0 ]; then part=("${S[@]:0:$half}"); else part=("${S[@]:$half}"); fi
  python3 eval/realtime_agent.py --url http://127.0.0.1:812$g/v1 --model q38 --parallel 4 \
    --transcripts $TX $DEPLOY5 --only "${part[@]}" --out $OUT > logs/teacher_ms_$g.log 2>&1 &
  ag+=($!)
done
wait "${ag[@]}"
kill "${srv[@]}"; sleep 30
echo "teacher traces $(ls $OUT | wc -l)" | tee -a $R
python3 - <<'P'
import glob, json, os
src, dst = 'runs/teacher/rt-q38-v5-ms', 'runs/teacher/notes-rt-q38-v5-ms'
os.makedirs(dst, exist_ok=True)
for f in glob.glob(f'{src}/*.json'):
    r = json.load(open(f))
    json.dump({'notes': r['notes'], 'prose': ''.join(n['text'].rstrip('。') + f" [{n['ts']}]。" for n in r['notes'])},
              open(f'{dst}/{os.path.basename(f)}', 'w'), ensure_ascii=False)
d = json.load(open('data/split_moneyshow.json'))
json.dump({'heldout': d['train'] + d['heldout']}, open('logs/split_ms_all_as_heldout.json', 'w'))
P
~/.venvs/cu13/bin/python -m vllm.entrypoints.openai.api_server --model bahadirakdemir/gemma-4-31B-it-text-fp8 \
  --served-model-name judge --tensor-parallel-size 2 --max-model-len 24000 --gpu-memory-utilization 0.85 \
  --max-num-seqs 8 --port 8700 > logs/judge_ms_teacher.log 2>&1 &
JU=$!
until curl -sf localhost:8700/v1/models >/dev/null; do sleep 15; done
python3 eval/judge_prose_tx.py --candidate runs/teacher/notes-rt-q38-v5-ms --split logs/split_ms_all_as_heldout.json \
  --transcripts $TX --judge-url http://127.0.0.1:8700/v1 --judge-model judge --parallel 16 \
  --out reports/judge_prose_tx_notes-rt-q38-v5-ms.json 2>&1 | tail -1 | tee -a $R
kill $JU; sleep 20
# training rows: train episodes only
mkdir -p runs/teacher/rt-q38-v5-ms-train
for s in $(python3 -c "import json; print(' '.join(json.load(open('data/split_moneyshow.json'))['train']))"); do
  ln -sf ../rt-q38-v5-ms/$s.json runs/teacher/rt-q38-v5-ms-train/$s.json
done
$PY distill/build_agent_sft.py --teacher runs/teacher/rt-q38-v5-ms-train --system v5 --base google/gemma-4-E4B-it \
  --transcripts $TX --judged reports/judge_prose_tx_notes-rt-q38-v5-ms.json \
  --reject contradicted,unsupported --out data/train/agent_sft_rows_ms.jsonl 2>&1 | grep -v -i warn | tail -2 | tee -a $R
echo "MS TEACHER DONE $(date)" | tee -a $R
