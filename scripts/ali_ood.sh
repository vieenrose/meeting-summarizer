#!/usr/bin/env bash
# Out-of-domain check: the agent (tuned v3x harness, 8k budget) on 20 AliMeeting business
# meetings -- a domain none of the training traces came from (they are all IVOD). Base Gemma-4-E2B
# vs the IVOD-distilled one vs the 27B teacher, judged against the transcript (faithfulness) and
# against the AliMeeting gold of an earlier Gemma-4-31B teacher (coverage, decision recall).
set -uo pipefail
cd /home/luigi/meeting-summarizer
R=reports/ali_ood.txt
T=data/alimeeting/transcripts; SPLIT=data/split_ali20.json; GOLD=runs/v2/ali-gold
H="--harness v3 --no-check --overview none --number-section --read-max-tokens 400 --restart-journal-tokens 2500 --ctx 8192"
ART=~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer
CUDA_VISIBLE_DEVICES=0 ~/ninfer/build/apps/ninfer-serve $ART --host 127.0.0.1 --port 8120 --max-context 32768 \
  --kv-capacity auto --max-concurrency 4 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/ninfer_ali.log 2>&1 &
NI=$!
until curl -sf localhost:8120/v1/models >/dev/null; do sleep 5; done
python3 eval/realtime_agent.py --url http://127.0.0.1:8120/v1 --model q38 --parallel 4 --transcripts $T --split $SPLIT $H \
  --out runs/student/ali-q38-27b > logs/ali_q38.log 2>&1 &
TQ=$!
for spec in "ali-gemma4-base|$HOME/Bonsai-demo/models/small/gemma4e2b/gemma-4-E2B_q4_0-it.gguf" "ali-gemma4-ft|$PWD/runs/sft/agent/ft-ep0f16-q4_0.gguf"; do
  IFS='|' read -r tag m <<< "$spec"
  CUDA_VISIBLE_DEVICES=1 ~/llama.cpp/build-cuda/bin/llama-server -m $m -ngl 99 -c 131072 -np 4 --jinja --swa-full --port 8140 --alias rt > logs/$tag.srv.log 2>&1 &
  S=$!
  until curl -sf localhost:8140/health >/dev/null; do sleep 3; done
  python3 eval/realtime_agent.py --url http://127.0.0.1:8140/v1 --model rt --parallel 4 --transcripts $T --split $SPLIT $H \
    --phone-pp 34.4 --phone-tg 7.0 --out runs/student/$tag > logs/$tag.log 2>&1
  kill $S; sleep 5
done
wait $TQ; kill $NI; sleep 20
~/.venvs/cu13/bin/python -m vllm.entrypoints.openai.api_server --model bahadirakdemir/gemma-4-31B-it-text-fp8 \
  --served-model-name judge --tensor-parallel-size 2 --max-model-len 24000 --gpu-memory-utilization 0.85 \
  --max-num-seqs 8 --port 8700 > logs/judge_ali.log 2>&1 &
JU=$!
until curl -sf localhost:8700/v1/models >/dev/null; do sleep 15; done
J="--judge-url http://127.0.0.1:8700/v1 --judge-model judge --split $SPLIT --transcripts $T"
for tag in ali-gemma4-base ali-gemma4-ft ali-q38-27b; do
  python3 - $tag <<'P'
import glob, json, os, random, sys
src = f'runs/student/{sys.argv[1]}'; dst = f'runs/student/nj25-{sys.argv[1]}'
os.makedirs(dst, exist_ok=True)
for f in glob.glob(f'{src}/*.json'):
    s = os.path.basename(f); r = json.load(open(f)); rng = random.Random(s + '25')
    ns = rng.sample(r['notes'], min(25, len(r['notes'])))
    json.dump({'notes': r['notes'], 'prose': ''.join(n['text'].rstrip('。') + f" [{n['ts']}]。" for n in ns)},
              open(f'{dst}/{s}', 'w'), ensure_ascii=False)
P
  for d in runs/student/$tag runs/student/nj25-$tag; do
    python3 eval/judge_prose_tx.py --candidate $d $J --out reports/judge_prose_tx_$(basename $d).json 2>&1 | tail -1 | tee -a $R
  done
  python3 eval/judge_prose.py --candidate runs/student/$tag --gold $GOLD --split $SPLIT --judge-url http://127.0.0.1:8700/v1 \
    --judge-model judge --out reports/judge_prose_$tag.json 2>&1 | tail -1 | tee -a $R
  python3 eval/minutes_report.py --run $tag --gold $GOLD | tail -1 | sed "s/^/$tag /" | tee -a $R
done
kill $JU
python3 eval/rt_report.py "ali-*" | tee -a $R
echo "ALI DONE" | tee -a $R
