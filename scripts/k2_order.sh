#!/usr/bin/env bash
# K2 note-order fix: the r10-r16 DPO "chosen" texts were K2's own unsorted outputs, so NLL taught disorder.
# From r16n: replay/DPO mix with chosen+rejected sorted by time, + 443 order pairs (sorted vs as written).
set -uo pipefail
export VIBEVOICE_PLUGIN=/tmp/claude-1001/-home-luigi-meeting-summarizer/6312b033-6664-4ef1-aef7-ef197e440822/scratchpad/stub PYTHONPATH=/tmp/claude-1001/-home-luigi-meeting-summarizer/6312b033-6664-4ef1-aef7-ef197e440822/scratchpad/stub
cd /home/luigi/meeting-summarizer
S=/tmp/claude-1001/-home-luigi-meeting-summarizer/6312b033-6664-4ef1-aef7-ef197e440822/scratchpad; R=reports/k2_q8.txt; PY=~/.venvs/vllm/bin/python
source <(sed -n '/^train() {/,/^}/p' $S/r12.sh)
source <(sed -n '/^judge_up() {/,/^}/p' $S/r13.sh)
until grep -qE "MS PROSE DONE|gptq failed again|msp failed" reports/moneyshow.txt; do sleep 60; done
pkill -f "[s]erved-model-name judge"; sleep 30
echo "== k2 order round $(date)" | tee -a $R
BASE=runs/sft/k2-r16n/lora/epoch0
ROWS=data/train/k2_order_mix.jsonl train 0 29592 k2-ordA --ls 0.1 --val-rows data/train/k2_r10_dpo_sorted.jsonl & PA=$!
ROWS=data/train/k2_order_mix.jsonl train 1 29593 k2-ordB --ls 0.1 --lr 2e-6 --val-rows data/train/k2_r10_dpo_sorted.jsonl & PB=$!
wait $PA $PB
judge_up 8
for T in k2-ordA k2-ordB; do [ -f runs/sft/$T/ft-q8_0.gguf ] && bash $S/eval_h38.sh $T; done
python3 - <<'P' | tee -a $R
import json,glob
def sec(t):
    s=0
    for x in t.split(':'): s=s*60+int(x)
    return s
for run in ['h38-k2-r16n','h38-k2-ordA','h38-k2-ordB']:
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
echo "K2 ORDER DONE $(date)" | tee -a $R
