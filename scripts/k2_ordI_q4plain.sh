#!/usr/bin/env bash
# Plain (non-QAT) Q4_0 of ordI, evaluated on h38 alongside the QAT Q4 (second student server).
set -uo pipefail
export VIBEVOICE_PLUGIN=/tmp/claude-1001/-home-luigi-meeting-summarizer/6312b033-6664-4ef1-aef7-ef197e440822/scratchpad/stub PYTHONPATH=/tmp/claude-1001/-home-luigi-meeting-summarizer/6312b033-6664-4ef1-aef7-ef197e440822/scratchpad/stub
cd /home/luigi/meeting-summarizer
S=/tmp/claude-1001/-home-luigi-meeting-summarizer/6312b033-6664-4ef1-aef7-ef197e440822/scratchpad; R=reports/k2_q8.txt; PY=~/.venvs/vllm/bin/python; out=runs/sft/k2-ordI-q4p
until grep -qE "k2-ordI-qat4/ft-q8_0.gguf|ordI qat failed|ordI q4 gguf failed" $R; do sleep 30; done
$PY distill/merge_agent_lora.py --base runs/sft/k2-ordI/lora/epoch0 --adapter runs/sft/k2-ordI/lora/epoch0 --quant Q4_0   --converter scripts/convert_k2_gguf.py --out $out/ft-q8_0.gguf --tmp $out/tmp > logs/gguf_k2-ordI-q4p.log 2>&1 || { echo "ordI q4p gguf failed" | tee -a $R; exit 1; }
rm -rf $out/tmp; echo "k2-ordI-q4p gguf ok (plain Q4_0)" | tee -a $R
python3 ~/llama.cpp/gguf-py/gguf/scripts/gguf_new_metadata.py --chat-template-file templates/k2_nothink.jinja $out/ft-q8_0.gguf   runs/release/k2-ordI/K2-Horizon-0.9B-meeting-agent-zh-q4_0.gguf --force > /dev/null 2>&1
until curl -sf localhost:8700/v1/models >/dev/null; do sleep 15; done
# the QAT script kills $S/judge.pid when its own eval ends: keep the judge alive until this eval ends too
JP=$(cat $S/judge.pid); sleep 1d & echo $! > $S/judge.pid
sleep 60; bash $S/eval_h38_b.sh k2-ordI-q4p
python3 - <<'P' | tee -a $R
import json,glob
def sec(t):
    s=0
    for x in t.split(':'): s=s*60+int(x)
    return s
n=o=0
for f in glob.glob('runs/student/h38-k2-ordI-q4p/*.json'):
    last=-1
    for x in json.load(open(f))['notes']:
        try: s=sec(x['ts'])
        except Exception: continue
        n+=1; o+=s<last-60; last=max(last,s)
print(f'order h38-k2-ordI-q4p: {n} notes, backward {o/max(n,1):.1%}')
P
grep -h "decision recall" logs/eval_h38_k2-ordI-q4p.log | tee -a $R
kill $JP 2>/dev/null
echo "K2 ORDI Q4P DONE $(date)" | tee -a $R
