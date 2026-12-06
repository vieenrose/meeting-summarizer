#!/usr/bin/env bash
# K2 order round 4 (recall repair of ordE): G = DPO from ordE + sorted missed-key-point pairs (r17); H = soup 0.5 ordE/r16n.
set -uo pipefail
export VIBEVOICE_PLUGIN=/tmp/claude-1001/-home-luigi-meeting-summarizer/6312b033-6664-4ef1-aef7-ef197e440822/scratchpad/stub PYTHONPATH=/tmp/claude-1001/-home-luigi-meeting-summarizer/6312b033-6664-4ef1-aef7-ef197e440822/scratchpad/stub
cd /home/luigi/meeting-summarizer
S=/tmp/claude-1001/-home-luigi-meeting-summarizer/6312b033-6664-4ef1-aef7-ef197e440822/scratchpad; R=reports/k2_q8.txt; PY=~/.venvs/vllm/bin/python; D=data/train
source <(sed -n '/^train() {/,/^}/p' $S/r12.sh)
source <(sed -n '/^judge_up() {/,/^}/p' $S/r13.sh)
pkill -f "[s]erved-model-name judge"; kill $(cat logs/dev_student.pid logs/dev_student_b.pid 2>/dev/null) 2>/dev/null
until [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1) -lt 4000 ]; do sleep 5; done
echo "== k2 order round 4 $(date)" | tee -a $R
BASE=runs/sft/k2-ordE/lora/epoch0
ROWS=$D/k2_order4_mix.jsonl train 0 29598 k2-ordG --ls 0.1 --lr 1e-6 --val-rows $D/k2_r10_dpo_sorted.jsonl & PA=$!
( H=runs/sft/k2-ordH; $PY $S/soup.py runs/sft/k2-ordE/lora/epoch0 runs/sft/k2-r16n/lora/epoch0 0.5 $H/lora/epoch0 | tee -a $R
  CUDA_VISIBLE_DEVICES=1 $PY distill/merge_agent_lora.py --base runs/sft/k2-r16n/lora/epoch0 --adapter $H/lora/epoch0 --quant Q8_0     --converter scripts/convert_k2_gguf.py --out $H/ft-q8_0.gguf --tmp $H/tmp > logs/gguf_k2-ordH.log 2>&1 && rm -rf $H/tmp && echo "k2-ordH gguf ok" | tee -a $R ) & PB=$!
wait $PA $PB
judge_up 8
bash $S/eval_h38.sh k2-ordG & E1=$!
sleep 60; bash $S/eval_h38_b.sh k2-ordH & E2=$!
wait $E1 $E2
python3 - <<'P' | tee -a $R
import json,glob
def sec(t):
    s=0
    for x in t.split(':'): s=s*60+int(x)
    return s
for run in ['h38-k2-ordE','h38-k2-ordG','h38-k2-ordH']:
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
echo "K2 ORDER4 DONE $(date)" | tee -a $R
