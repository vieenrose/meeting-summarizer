#!/usr/bin/env bash
# Bake-off: which ~2B Q4_0 model best drives the realtime reading agent (eval/realtime_agent.py)?
# Same agent, same 10 held-out sessions (data/split_rt_bakeoff.json), same judge. Two models at a
# time, one per GPU. Phone speeds (tok/s, Reno7 CPU, 8 threads) feed the realtime timing model;
# traces keep token counts, so timings can be recomputed once a speed is re-measured.
# Then, after the Bonsai 2 judging (reports/v2_ja.txt ends with JA DONE), judge every run.
set -uo pipefail
cd /home/luigi/meeting-summarizer
M=~/Bonsai-demo/models
REPORT=reports/rt_bakeoff.txt
# tag | gguf | phone prefill | phone decode
MODELS=(
  "q35-2b|$M/q35/Qwen3.5-2B-Q4_0.gguf|40.4|8.8"
  "lfm25-2.6b|$M/lfm/LFM2.5-2.6B-Q4_0.gguf|35.0|8.0"
  "minicpm5-2b|$M/small/minicpm5/MiniCPM5-2B-Q4_0.gguf|${MINICPM_PP:-35}|${MINICPM_TG:-8}"
  "gemma4-e2b|$M/small/gemma4e2b/gemma-4-E2B_q4_0-it.gguf|${GEMMA_PP:-35}|${GEMMA_TG:-8}"
  "lfm25-1.2b|$M/lfm/LFM2.5-1.2B-Instruct-Q4_0.gguf|78.1|18.2"
  "lfm25-8b-a1b|$M/lfm/LFM2.5-8B-A1B-Q4_0.gguf|24.5|9.0"
)

run_model() {   # gpu port spec
  local gpu=$1 port=$2 tag gguf pp tg
  IFS='|' read -r tag gguf pp tg <<< "$3"
  local out=runs/student/rt-$tag
  [ "$(ls $out 2>/dev/null | wc -l)" -ge 10 ] && return
  CUDA_VISIBLE_DEVICES=$gpu ~/Bonsai-demo/bin/cuda/llama-server -m $gguf -ngl 99 -c 131072 -np 4 --jinja \
    --port $port --alias rt > logs/rt_server_$tag.log 2>&1 &
  local srv=$!
  until curl -sf localhost:$port/health >/dev/null; do
    kill -0 $srv 2>/dev/null || { echo "$tag: server died" | tee -a $REPORT; return; }
    sleep 5
  done
  python3 eval/realtime_agent.py --url http://127.0.0.1:$port/v1 --model rt --parallel 4 \
    --split data/split_rt_bakeoff.json --phone-pp $pp --phone-tg $tg --out $out 2>&1 \
    | grep -v -i warning | sed "s/^/$tag /" | tee -a logs/rt_bakeoff_gen.log
  kill $srv; sleep 5; kill -9 $srv 2>/dev/null
}

for ((i = 0; i < ${#MODELS[@]}; i += 2)); do
  run_model 0 8110 "${MODELS[i]}" &
  [ -n "${MODELS[i+1]:-}" ] && run_model 1 8111 "${MODELS[i+1]}" &
  wait
done
echo "GEN DONE" | tee -a $REPORT

until grep -q "JA DONE" reports/v2_ja.txt 2>/dev/null; do sleep 60; done
# The Bonsai 2 wrap-up kills every GPU process: finish any run it interrupted (done sessions are skipped).
for ((i = 0; i < ${#MODELS[@]}; i += 2)); do
  run_model 0 8110 "${MODELS[i]}" &
  [ -n "${MODELS[i+1]:-}" ] && run_model 1 8111 "${MODELS[i+1]}" &
  wait
done
# Notes: 25 sampled per session, judged like the Bonsai journal notes (nj25-*).
python3 - <<'P'
import glob, json, os, random, re
for src in glob.glob('runs/student/rt-*'):
    dst = src.replace('/rt-', '/nj25-rt-')
    os.makedirs(dst, exist_ok=True)
    for f in glob.glob(f'{src}/ivod_*.json'):
        s = os.path.basename(f); r = json.load(open(f)); rng = random.Random(s + '25')
        ns = rng.sample(r['notes'], min(25, len(r['notes'])))
        prose = ''.join(n['text'].rstrip('。') + f" [{n['ts']}]。" for n in ns)
        json.dump({'notes': r['notes'], 'prose': prose}, open(f'{dst}/{s}', 'w'), ensure_ascii=False)
P

RT=$(ls -d runs/student/rt-* runs/student/nj25-rt-* | tr '\n' ' ')
JUDGE_SCRIPT=judge_prose_tx DIRS="$RT" bash scripts/v2_judge.sh >> logs/rt_bakeoff_judge.log 2>&1
JUDGE_SCRIPT=judge_prose DIRS="$(ls -d runs/student/rt-* | tr '\n' ' ')" bash scripts/v2_judge.sh >> logs/rt_bakeoff_judge.log 2>&1
grep -E "rt-" reports/v2_sft_night.txt | tail -n 24 | tee -a $REPORT
for d in runs/student/rt-*; do echo "== $(basename $d)"; python3 eval/minutes_report.py --run $(basename $d); done | tee -a $REPORT
echo "BAKEOFF DONE" | tee -a $REPORT
