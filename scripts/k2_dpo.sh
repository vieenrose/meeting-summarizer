#!/usr/bin/env bash
# DPO for the CPT'd K2 (runs/sft/k2-cpt, best SFT epoch 1) on its own judged on-policy traces, like E4B DPO2:
# K2 reads the 40 on-policy training sessions (llama.cpp Q8_0, deployment settings), the judge checks every
# note, distill/build_dpo_pairs.py rewrites the bad ones; fix-only pairs; full-FT DPO (beta 0.1, NLL 0.5);
# Q8_0; quick eval (13 sessions, 4k) with scripts/rt_dev.sh.
set -uo pipefail
cd /home/luigi/meeting-summarizer
R=reports/k2_dpo.txt
PY=~/.venvs/vllm/bin/python
SFT=$PWD/runs/sft/k2-cpt/lora/epoch1
T=k2-cptdpo; out=runs/sft/$T
echo "start $(date)" | tee -a $R
until ! pgrep -f "[o]ut runs/student/onp-k2cpt" >/dev/null; do sleep 30; done
grep -c "notes (" logs/onp_k2cpt.log | sed 's/^/onp sessions read: /' | tee -a $R
python3 - <<'P'
import glob, json, os
src = 'runs/student/onp-k2cpt'; dst = 'runs/student/notes-onp-k2cpt'
os.makedirs(dst, exist_ok=True)
for f in glob.glob(f'{src}/*.json'):
    r = json.load(open(f))
    if 'notes' not in r: continue
    prose = ''.join(n['text'].rstrip('。') + f" [{n['ts']}]。" for n in r['notes'])
    json.dump({'notes': r['notes'], 'prose': prose}, open(f'{dst}/{os.path.basename(f)}', 'w'), ensure_ascii=False)
P
python3 eval/judge_prose_tx.py --candidate runs/student/notes-onp-k2cpt --judge-url http://127.0.0.1:8700/v1 --judge-model judge --parallel 16 \
  --split data/split_onpolicy40.json --transcripts data/v2/transcripts --out reports/judge_prose_tx_notes-onp-k2cpt.json 2>&1 | tail -1 | tee -a $R
python3 distill/build_dpo_pairs.py --traces runs/student/onp-k2cpt --judged reports/judge_prose_tx_notes-onp-k2cpt.json \
  --out data/train/agent_dpo_pairs_onp_k2.jsonl > logs/build_dpo_pairs_k2.log 2>&1 || { echo "pairs failed" | tee -a $R; exit 1; }
grep -v -i warn logs/build_dpo_pairs_k2.log | tail -1 | tee -a $R
python3 -c "
import json
rs = [json.loads(l) for l in open('data/train/agent_dpo_pairs_onp_k2.jsonl')]
ok = [r for r in rs if r['fixed'] and not r['dropped'] and not r['failed']]
open('data/train/agent_dpo_pairs_onp_k2_fixonly.jsonl', 'w').writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in ok)
print('fix-only pairs', len(ok), 'of', len(rs))" | tee -a $R
# free both GPUs (judge + student) for training
for p in $(pgrep -f '^/home/luigi/.venvs/cu13/bin/python -m vllm') $(cat logs/dev_student.pid 2>/dev/null); do kill $p; done
until [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1) -lt 4000 ]; do sleep 5; done
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -m torch.distributed.run --nproc_per_node 2 --master_port 29573 \
  distill/sft_agent.py --base $SFT --template k2-nothink --full --dpo --beta 0.1 --nll 0.5 --lr 1e-6 --epochs 1 --accum 8 \
  --rows data/train/agent_dpo_pairs_onp_k2_fixonly.jsonl --out $out/lora > logs/dpo_$T.log 2>&1 || { echo "dpo failed" | tee -a $R; exit 1; }
grep -E "dpo val|val loss" logs/dpo_$T.log | tee -a $R
$PY distill/merge_agent_lora.py --base $SFT --adapter $out/lora/epoch0 --quant Q8_0 --converter scripts/convert_k2_gguf.py \
  --out $out/ft-q8_0.gguf > logs/merge_$T.log 2>&1 || { echo "merge failed" | tee -a $R; exit 1; }
DEPLOY="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096"
env SERVER_ARGS="--skip-chat-parsing --chat-template-file $PWD/templates/k2_nothink.jinja" STUDENT_CTX=24576 \
  MODEL=$PWD/$out/ft-q8_0.gguf PREFIX=q12 SPLIT=data/split_rt_quick12.json \
  bash scripts/rt_dev.sh $T $DEPLOY 2>&1 | tee -a $R
grep -E "recall|決議|待辦" reports/*q12-$T* 2>/dev/null | head -3
echo "K2 DPO DONE $(date)" | tee -a $R
