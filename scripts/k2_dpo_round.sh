#!/usr/bin/env bash
# One on-policy DPO round for K2: the model GGUF reads the 40 on-policy sessions, the judge checks every note,
# build_dpo_pairs rewrites the bad ones; fix-only pairs; full-FT DPO from CKPT; Q8_0; q12 4k eval.
# usage: CKPT=<hf dir> GGUF=<gguf of CKPT> T=<new tag> [LR=1e-6 BETA=0.1 NLL=0.5] k2_dpo_round.sh
set -uo pipefail
cd /home/luigi/meeting-summarizer
LR=${LR:-1e-6}; BETA=${BETA:-0.1}; NLL=${NLL:-0.5}
R=reports/k2_dpo_rounds.txt; PY=~/.venvs/vllm/bin/python; out=runs/sft/$T; onp=runs/student/onp-$T
DEPLOY="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096"
SRV="--skip-chat-parsing --chat-template-file $PWD/templates/k2_nothink.jinja"
echo "== $T from $CKPT lr $LR beta $BETA nll $NLL start $(date)" | tee -a $R
if [ ! -s data/train/agent_dpo_pairs_$T.jsonl ]; then
  # judge + student up (rt_dev.sh logic) with an empty eval: start servers via a no-op split is overkill; inline
  if ! curl -sf localhost:8700/v1/models >/dev/null; then
    ~/.venvs/cu13/bin/python -m vllm.entrypoints.openai.api_server --model bahadirakdemir/gemma-4-31B-it-text-fp8 \
      --served-model-name judge --tensor-parallel-size 2 --max-model-len 24000 --gpu-memory-utilization 0.62 \
      --max-num-seqs 8 --port 8700 > logs/judge_dev.log 2>&1 &
    echo $! > logs/judge_dev.pid
    until curl -sf localhost:8700/v1/models >/dev/null; do sleep 15; done
  fi
  if ! curl -sf localhost:8140/health >/dev/null || [ "$(cat logs/dev_student.model 2>/dev/null)" != "$GGUF" ]; then
    kill $(cat logs/dev_student.pid 2>/dev/null) 2>/dev/null; sleep 5
    echo "$GGUF" > logs/dev_student.model
    CUDA_VISIBLE_DEVICES=1 ~/llama.cpp/build-cuda/bin/llama-server -m $GGUF -ngl 99 -c 24576 -np 4 --jinja --swa-full \
      --port 8140 --alias rt $SRV > logs/dev_student.log 2>&1 &
    echo $! > logs/dev_student.pid
    until curl -sf localhost:8140/health >/dev/null; do sleep 3; done
  fi
  python3 eval/realtime_agent.py --url http://127.0.0.1:8140/v1 --model rt --parallel 4 --split ${ONP_SPLIT:-data/split_onpolicy40.json} \
    --transcripts ${TX:-data/v2/transcripts} --phone-pp 34.6 --phone-tg 7.0 --out $onp $DEPLOY > logs/onp_$T.log 2>&1
  python3 - $onp <<'P'
import glob, json, os, sys
src = sys.argv[1]; dst = src.replace('onp-', 'notes-onp-')
os.makedirs(dst, exist_ok=True)
for f in glob.glob(f'{src}/*.json'):
    r = json.load(open(f))
    if 'notes' not in r: continue
    prose = ''.join(n['text'].rstrip('。') + f" [{n['ts']}]。" for n in r['notes'])
    json.dump({'notes': r['notes'], 'prose': prose}, open(f'{dst}/{os.path.basename(f)}', 'w'), ensure_ascii=False)
P
  python3 eval/judge_prose_tx.py --candidate runs/student/notes-onp-$T --judge-url http://127.0.0.1:8700/v1 --judge-model judge --parallel 16 \
    --split ${ONP_SPLIT:-data/split_onpolicy40.json} --transcripts ${TX:-data/v2/transcripts} --out reports/judge_prose_tx_notes-onp-$T.json 2>&1 | tail -1 | tee -a $R
  python3 distill/build_dpo_pairs.py --traces $onp --judged reports/judge_prose_tx_notes-onp-$T.json --transcripts ${TX:-data/v2/transcripts} \
    --out data/train/agent_dpo_pairs_$T.all.jsonl > logs/build_dpo_pairs_$T.log 2>&1 || { echo "pairs FAILED" | tee -a $R; exit 1; }
  grep -v -i warn logs/build_dpo_pairs_$T.log | tail -1 | tee -a $R
  python3 -c "
import json
rs = [json.loads(l) for l in open('data/train/agent_dpo_pairs_$T.all.jsonl')]
ok = [r for r in rs if r['fixed'] and not r['dropped'] and not r['failed']]
open('data/train/agent_dpo_pairs_$T.jsonl', 'w').writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in ok)
print('fix-only pairs', len(ok), 'of', len(rs))" | tee -a $R
fi
[ -n "${PAIRS_EXTRA:-}" ] && cat data/train/agent_dpo_pairs_$T.jsonl $PAIRS_EXTRA > data/train/agent_dpo_pairs_$T.comb.jsonl && PAIRS=$T.comb && wc -l data/train/agent_dpo_pairs_$T.comb.jsonl | tee -a $R
for p in $(pgrep -f '^/home/luigi/.venvs/cu13/bin/python -m vllm') $(cat logs/dev_student.pid 2>/dev/null); do kill $p; done
until [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1) -lt 4000 ]; do sleep 5; done
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -m torch.distributed.run --nproc_per_node 2 --master_port 29573 \
  distill/sft_agent.py --base $CKPT --template k2-nothink --full ${EXTRA:-} --dpo --beta $BETA --nll $NLL --lr $LR --epochs 1 --accum 8 \
  --rows data/train/agent_dpo_pairs_${PAIRS:-$T}.jsonl --out $out/lora > logs/dpo_$T.log 2>&1 || { echo "dpo FAILED" | tee -a $R; exit 1; }
grep -E "dpo val" logs/dpo_$T.log | tail -1 | tee -a $R
$PY distill/merge_agent_lora.py --base $CKPT --adapter $out/lora/epoch0 --quant Q8_0 --converter scripts/convert_k2_gguf.py --tmp ${MERGE_TMP:-/dev/shm} \
  --out $out/ft-q8_0.gguf > logs/merge_$T.log 2>&1 || { echo "merge FAILED" | tee -a $R; exit 1; }
env SERVER_ARGS="$SRV" STUDENT_CTX=24576 MODEL=$PWD/$out/ft-q8_0.gguf PREFIX=q12 SPLIT=data/split_rt_quick12.json \
  bash scripts/rt_dev.sh $T $DEPLOY 2>&1 | tail -9 | tee -a $R
python3 eval/minutes_report.py --run q12-$T --gold runs/v2/w4000 | tail -1 | tee -a $R
echo "ROUND DONE $T $(date)" | tee -a $R
