#!/usr/bin/env bash
# K2 order round 5: soups closer to ordE (a = share of r16n): I a=0.25, J a=0.35. H (a=0.5) had recall 79 % but 4.5 % backward.
set -uo pipefail
export VIBEVOICE_PLUGIN=/tmp/claude-1001/-home-luigi-meeting-summarizer/6312b033-6664-4ef1-aef7-ef197e440822/scratchpad/stub PYTHONPATH=/tmp/claude-1001/-home-luigi-meeting-summarizer/6312b033-6664-4ef1-aef7-ef197e440822/scratchpad/stub
cd /home/luigi/meeting-summarizer
S=/tmp/claude-1001/-home-luigi-meeting-summarizer/6312b033-6664-4ef1-aef7-ef197e440822/scratchpad; R=reports/k2_q8.txt; PY=~/.venvs/vllm/bin/python
source <(sed -n '/^judge_up() {/,/^}/p' $S/r13.sh)
pkill -f "[s]erved-model-name judge"; kill $(cat logs/dev_student.pid logs/dev_student_b.pid 2>/dev/null) 2>/dev/null
until [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1) -lt 4000 ]; do sleep 5; done
echo "== k2 order round 5 $(date)" | tee -a $R
soup() { local T=$1 a=$2 g=$3 H=runs/sft/$1
  $PY $S/soup.py runs/sft/k2-ordE/lora/epoch0 runs/sft/k2-r16n/lora/epoch0 $a $H/lora/epoch0 | sed "s/^/$T /" | tee -a $R
  CUDA_VISIBLE_DEVICES=$g $PY distill/merge_agent_lora.py --base runs/sft/k2-r16n/lora/epoch0 --adapter $H/lora/epoch0 --quant Q8_0     --converter scripts/convert_k2_gguf.py --out $H/ft-q8_0.gguf --tmp $H/tmp > logs/gguf_$T.log 2>&1 && rm -rf $H/tmp && echo "$T gguf ok" | tee -a $R; }
soup k2-ordI 0.25 0 & PA=$!; soup k2-ordJ 0.35 1 & PB=$!; wait $PA $PB
judge_up 8
bash $S/eval_h38.sh k2-ordI & E1=$!
sleep 60; bash $S/eval_h38_b.sh k2-ordJ & E2=$!
wait $E1 $E2
python3 - <<'P' | tee -a $R
import json,glob
def sec(t):
    s=0
    for x in t.split(':'): s=s*60+int(x)
    return s
for run in ['h38-k2-ordI','h38-k2-ordJ']:
    n=o=0
    for f in glob.glob(f'runs/student/{run}/*.json'):
        last=-1
        for x in json.load(open(f))['notes']:
            try: s=sec(x['ts'])
            except Exception: continue
            n+=1; o+=s<last-60; last=max(last,s)
    print(f'order {run}: {n} notes, backward {o/max(n,1):.1%}')
P
grep -h "decision recall" logs/eval_h38_k2-ordI.log logs/eval_h38_k2-ordJ.log | tee -a $R
kill $(cat $S/judge.pid) 2>/dev/null
echo "K2 ORDER5 DONE $(date)" | tee -a $R
