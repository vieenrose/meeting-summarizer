#!/usr/bin/env bash
# K2 order round 3: order pairs from k2-ordD sampled on all r10 train windows (2x, T 0.7), DPO from ordD.
set -uo pipefail
export VIBEVOICE_PLUGIN=/tmp/claude-1001/-home-luigi-meeting-summarizer/6312b033-6664-4ef1-aef7-ef197e440822/scratchpad/stub PYTHONPATH=/tmp/claude-1001/-home-luigi-meeting-summarizer/6312b033-6664-4ef1-aef7-ef197e440822/scratchpad/stub
cd /home/luigi/meeting-summarizer
S=/tmp/claude-1001/-home-luigi-meeting-summarizer/6312b033-6664-4ef1-aef7-ef197e440822/scratchpad; R=reports/k2_q8.txt; PY=~/.venvs/vllm/bin/python; D=data/train
source <(sed -n '/^train() {/,/^}/p' $S/r12.sh)
source <(sed -n '/^judge_up() {/,/^}/p' $S/r13.sh)
until grep -q "K2 ORDER2 DONE" $R; do sleep 30; done
pkill -f "[s]erved-model-name judge"; kill $(cat logs/dev_student.pid logs/dev_student_b.pid 2>/dev/null) 2>/dev/null
until [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1) -lt 4000 ]; do sleep 5; done
echo "== k2 order round 3 $(date)" | tee -a $R
for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g ~/llama.cpp/build-cuda/bin/llama-server -m $PWD/runs/sft/k2-ordD/ft-q8_0.gguf -ngl 99 -c 65536 -np 8 --jinja --swa-full     --port 815$g --alias rt --skip-chat-parsing --chat-template-file templates/k2_nothink.jinja > logs/ord3_srv$g.log 2>&1 &
  echo $! > $S/ord3_srv$g.pid
done
until curl -sf localhost:8150/health >/dev/null && curl -sf localhost:8151/health >/dev/null; do sleep 3; done
python3 $S/order_sample.py http://127.0.0.1:8150/v1,http://127.0.0.1:8151/v1 $D/k2_ord3_samples.jsonl 2 > logs/ord3_sample.log 2>&1
kill $(cat $S/ord3_srv0.pid) $(cat $S/ord3_srv1.pid); sleep 10
python3 $S/order_pairs.py $D/k2_ord3_samples.jsonl $D/k2_order2_mix.jsonl $D/k2_order3_mix.jsonl | tee -a $R
BASE=runs/sft/k2-ordD/lora/epoch0
ROWS=$D/k2_order3_mix.jsonl train 0 29596 k2-ordE --ls 0.1 --lr 2e-6 --val-rows $D/k2_r10_dpo_sorted.jsonl & PA=$!
ROWS=$D/k2_order3_mix.jsonl train 1 29597 k2-ordF --ls 0.1 --lr 4e-6 --val-rows $D/k2_r10_dpo_sorted.jsonl & PB=$!
wait $PA $PB
judge_up 8
bash $S/eval_h38.sh k2-ordE & E1=$!
sleep 60; bash $S/eval_h38_b.sh k2-ordF & E2=$!
wait $E1 $E2
python3 - <<'P' | tee -a $R
import json,glob
def sec(t):
    s=0
    for x in t.split(':'): s=s*60+int(x)
    return s
for run in ['h38-k2-r16n','h38-k2-ordD','h38-k2-ordE','h38-k2-ordF']:
    n=o=0
    for f in glob.glob(f'runs/student/{run}/*.json'):
        last=-1
        for x in json.load(open(f))['notes']:
            try: s=sec(x['ts'])
            except Exception: continue
            n+=1; o+=s<last-60; last=max(last,s)
    print(f'order {run}: {n} notes, backward {o/max(n,1):.1%}')
P
kill $(cat $S/judge.pid) 2>/dev/null
echo "K2 ORDER3 DONE $(date)" | tee -a $R
