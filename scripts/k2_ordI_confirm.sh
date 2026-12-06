#!/usr/bin/env bash
# Two more h38 runs of ordI (soup 0.25), in parallel, to confirm recall >= 75 % and backward < 1 %.
set -uo pipefail
export VIBEVOICE_PLUGIN=/tmp/claude-1001/-home-luigi-meeting-summarizer/6312b033-6664-4ef1-aef7-ef197e440822/scratchpad/stub PYTHONPATH=/tmp/claude-1001/-home-luigi-meeting-summarizer/6312b033-6664-4ef1-aef7-ef197e440822/scratchpad/stub
cd /home/luigi/meeting-summarizer
S=/tmp/claude-1001/-home-luigi-meeting-summarizer/6312b033-6664-4ef1-aef7-ef197e440822/scratchpad; R=reports/k2_q8.txt
source <(sed -n '/^judge_up() {/,/^}/p' $S/r13.sh)
pkill -f "[s]erved-model-name judge"; kill $(cat logs/dev_student.pid logs/dev_student_b.pid 2>/dev/null) 2>/dev/null
judge_up 8
bash $S/eval_h38.sh k2-ordI2 & E1=$!
sleep 60; bash $S/eval_h38_b.sh k2-ordI3 & E2=$!
wait $E1 $E2
python3 - <<'P' | tee -a $R
import json,glob
def sec(t):
    s=0
    for x in t.split(':'): s=s*60+int(x)
    return s
for run in ['h38-k2-ordI','h38-k2-ordI2','h38-k2-ordI3']:
    n=o=0
    for f in glob.glob(f'runs/student/{run}/*.json'):
        last=-1
        for x in json.load(open(f))['notes']:
            try: s=sec(x['ts'])
            except Exception: continue
            n+=1; o+=s<last-60; last=max(last,s)
    print(f'order {run}: {n} notes, backward {o/max(n,1):.1%}')
P
grep -h "decision recall" logs/eval_h38_k2-ordI2.log logs/eval_h38_k2-ordI3.log | tee -a $R
kill $(cat $S/judge.pid) 2>/dev/null
echo "K2 ORDI CONFIRM DONE $(date)" | tee -a $R
