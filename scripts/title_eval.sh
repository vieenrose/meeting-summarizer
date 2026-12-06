#!/usr/bin/env bash
# After the v5 iteration: titles from the v5 journals (IVOD 38, AliMeeting 20), written by the v5
# student and, as an upper bound for the title step, by the judge model itself; judged 1-5.
set -uo pipefail
cd /home/luigi/meeting-summarizer
until grep -q "V5 DONE" reports/v5_iteration.txt 2>/dev/null; do sleep 60; done
R=reports/title_eval.txt
~/.venvs/cu13/bin/python -m vllm.entrypoints.openai.api_server --model bahadirakdemir/gemma-4-31B-it-text-fp8 \
  --served-model-name judge --tensor-parallel-size 2 --max-model-len 24000 --gpu-memory-utilization 0.72 \
  --max-num-seqs 8 --port 8700 > logs/judge_title.log 2>&1 &
JU=$!
until curl -sf localhost:8700/v1/models >/dev/null; do sleep 15; done
CUDA_VISIBLE_DEVICES=1 ~/llama.cpp/build-cuda/bin/llama-server -m $PWD/runs/sft/agent/ft-v5-q4_0.gguf -ngl 99 -c 16384 -np 4 \
  --jinja --port 8140 --alias rt > logs/title_student.log 2>&1 &
ST=$!
until curl -sf localhost:8140/health >/dev/null; do sleep 3; done
for c in "h38|runs/student/h38-ft-v5|data/split_rt_heldout38.json|runs/v2/w4000|data/v2/transcripts" \
         "ali|runs/student/ali-ft-v5|data/split_ali20.json|runs/v2/ali-gold|data/alimeeting/transcripts"; do
  IFS='|' read -r n run split gold tx <<< "$c"
  for t in "student|http://127.0.0.1:8140/v1:rt" "judge-model|http://127.0.0.1:8700/v1:judge"; do
    IFS='|' read -r who spec <<< "$t"
    python3 eval/title_eval.py --run $run --split $split --gold $gold --transcripts $tx --titler $spec \
      --judge http://127.0.0.1:8700/v1:judge --tag "$n/$who" --out reports/titles_${n}_${who}.json 2>&1 | tail -1 | tee -a $R
  done
done
kill $ST $JU
echo "TITLE DONE" | tee -a $R
