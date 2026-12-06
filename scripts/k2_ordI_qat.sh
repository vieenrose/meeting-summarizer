#!/usr/bin/env bash
# K2 ordI -> int4 block-32 QAT (self-KD from the float ordI), Q4_0 GGUF, h38 eval; release copies with the no-think template.
set -uo pipefail
export VIBEVOICE_PLUGIN=/tmp/claude-1001/-home-luigi-meeting-summarizer/6312b033-6664-4ef1-aef7-ef197e440822/scratchpad/stub PYTHONPATH=/tmp/claude-1001/-home-luigi-meeting-summarizer/6312b033-6664-4ef1-aef7-ef197e440822/scratchpad/stub
cd /home/luigi/meeting-summarizer
S=/tmp/claude-1001/-home-luigi-meeting-summarizer/6312b033-6664-4ef1-aef7-ef197e440822/scratchpad; R=reports/k2_q8.txt; PY=~/.venvs/vllm/bin/python; out=runs/sft/k2-ordI-qat4; B=runs/sft/k2-ordI/lora/epoch0
source <(sed -n '/^judge_up() {/,/^}/p' $S/r13.sh)
pkill -f "[s]erved-model-name judge"; kill $(cat logs/dev_student.pid logs/dev_student_b.pid 2>/dev/null) 2>/dev/null
until [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1) -lt 4000 ]; do sleep 5; done
echo "== k2 ordI qat4 $(date)" | tee -a $R
[ -d $out/lora/epoch0 ] || PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -m torch.distributed.run --nproc_per_node 2   --master_port 29576 distill/sft_agent.py --base $B --template k2-nothink --full --qat4 --self-kd   --lr 5e-6 --epochs 1 --accum 8 --rows data/train/agent_sft_rows_v8strict.jsonl --out $out/lora   > logs/sft_k2-ordI-qat4.log 2>&1 || { echo "ordI qat failed" | tee -a $R; exit 1; }
grep -E "val loss" logs/sft_k2-ordI-qat4.log | tee -a $R
$PY distill/merge_agent_lora.py --base $B --adapter $out/lora/epoch0 --quant Q4_0   --converter scripts/convert_k2_gguf.py --out $out/ft-q8_0.gguf --tmp $out/tmp > logs/gguf_k2-ordI-qat4.log 2>&1 || { echo "ordI q4 gguf failed" | tee -a $R; exit 1; }
rm -rf $out/tmp; ls -la $out/ft-q8_0.gguf | tee -a $R   # named ft-q8_0 only so eval_h38.sh finds it; it is Q4_0
mkdir -p runs/release/k2-ordI
for q in q8_0:runs/sft/k2-ordI/ft-q8_0.gguf q4_0-qat:$out/ft-q8_0.gguf; do
  python3 ~/llama.cpp/gguf-py/gguf/scripts/gguf_new_metadata.py --chat-template-file templates/k2_nothink.jinja ${q#*:}     runs/release/k2-ordI/K2-Horizon-0.9B-meeting-agent-zh-${q%%:*}.gguf --force > /dev/null 2>&1 || echo "metadata ${q%%:*} failed" | tee -a $R
done
judge_up 8
bash $S/eval_h38.sh k2-ordI-qat4
python3 - <<'P' | tee -a $R
import json,glob
def sec(t):
    s=0
    for x in t.split(':'): s=s*60+int(x)
    return s
n=o=0
for f in glob.glob('runs/student/h38-k2-ordI-qat4/*.json'):
    last=-1
    for x in json.load(open(f))['notes']:
        try: s=sec(x['ts'])
        except Exception: continue
        n+=1; o+=s<last-60; last=max(last,s)
print(f'order h38-k2-ordI-qat4: {n} notes, backward {o/max(n,1):.1%}')
P
grep -h "decision recall" logs/eval_h38_k2-ordI-qat4.log | tee -a $R
kill $(cat $S/judge.pid) 2>/dev/null
echo "K2 ORDI QAT DONE $(date)" | tee -a $R
