#!/usr/bin/env bash
set -uo pipefail
cd /home/luigi/meeting-summarizer
R=reports/v6_iteration.txt
DEPLOY5="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --restart-journal-tokens 2500 --ctx 8192"
judge_up() {
  ~/.venvs/cu13/bin/python -m vllm.entrypoints.openai.api_server --model bahadirakdemir/gemma-4-31B-it-text-fp8 \
    --served-model-name judge --tensor-parallel-size 2 --max-model-len 24000 --gpu-memory-utilization ${1:-0.85} \
    --max-num-seqs 16 --port 8700 > logs/judge_v6.log 2>&1 &
  JU=$!
  until curl -sf localhost:8700/v1/models >/dev/null; do sleep 15; done
}
for n in h38 ali; do
  j=runs/student/$n-ft-v5
  python3 distill/convert_targets.py --journals $j --urls http://127.0.0.1:8150/v1 --model rt --out runs/convert/$n-v5 > /dev/null 2>&1 & p1=$!
  python3 distill/convert_targets.py --journals $j --urls http://127.0.0.1:8151/v1 --model rt --out runs/convert/$n-v6 > /dev/null 2>&1 & p2=$!
  wait $p1 $p2
done
kill $(cat logs/convert_v5.pid) $(cat logs/convert_v6.pid); sleep 10
judge_up 0.85
for n in h38 ali; do for w in v5 v6 q38; do
  python3 eval/judge_prose_notes.py --dir runs/convert/$n-$w --judge-url http://127.0.0.1:8700/v1 \
    --out reports/judge_prose_notes_$n-$w.json 2>&1 | tail -1 | tee -a $R
done; done
kill $JU; sleep 20
# titles by v6 (v5's are in reports/title_eval.txt), and v6 still reading as well as v5
judge_up 0.72
CUDA_VISIBLE_DEVICES=1 ~/llama.cpp/build-cuda/bin/llama-server -m $PWD/runs/sft/agent/ft-v6-q4_0.gguf -ngl 99 -c 65536 -np 4 \
  --jinja --port 8140 --alias rt > logs/title_v6.srv.log 2>&1 &
ST=$!
until curl -sf localhost:8140/health >/dev/null; do sleep 3; done
python3 eval/title_eval.py --run runs/student/h38-ft-v5 --split data/split_rt_heldout38.json --gold runs/v2/w4000 \
  --titler http://127.0.0.1:8140/v1:rt --judge http://127.0.0.1:8700/v1:judge --tag h38/v6 --out reports/titles_h38_v6.json 2>&1 | tail -1 | tee -a $R
python3 eval/title_eval.py --run runs/student/ali-ft-v5 --split data/split_ali20.json --gold runs/v2/ali-gold \
  --transcripts data/alimeeting/transcripts --titler http://127.0.0.1:8140/v1:rt --judge http://127.0.0.1:8700/v1:judge \
  --tag ali/v6 --out reports/titles_ali_v6.json 2>&1 | tail -1 | tee -a $R
kill $ST $JU; sleep 20
env MODEL=$PWD/runs/sft/agent/ft-v6-q4_0.gguf TRANSCRIPTS=data/alimeeting/transcripts GOLD=runs/v2/ali-gold \
  SPLIT=data/split_ali20.json PREFIX=ali bash scripts/rt_dev.sh ft-v6 $DEPLOY5 > logs/eval_ali_v6.log 2>&1
env MODEL=$PWD/runs/sft/agent/ft-v6-q4_0.gguf PREFIX=h38 SPLIT=data/split_rt_heldout38.json \
  bash scripts/rt_dev.sh ft-v6 $DEPLOY5 > logs/eval_h38_v6.log 2>&1
for f in logs/eval_ali_v6.log logs/eval_h38_v6.log; do echo "== $f"; grep -E "^runs/student|^decision|precision" $f; done | tee -a $R
kill $(cat logs/judge_dev.pid) $(cat logs/dev_student.pid) 2>/dev/null
echo "V6 DONE $(date)" | tee -a $R
