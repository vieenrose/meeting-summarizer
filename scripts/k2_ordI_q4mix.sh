#!/usr/bin/env bash
# Q4 without retraining for K2 ordI: (A) Q4_0 body with Q8_0 embeddings/output, (B) Q4_K_M with an imatrix on training rows.
set -uo pipefail
S=/tmp/claude-1001/-home-luigi-meeting-summarizer/6312b033-6664-4ef1-aef7-ef197e440822/scratchpad
export VIBEVOICE_PLUGIN=$S/stub PYTHONPATH=$S/stub
cd /home/luigi/meeting-summarizer; R=reports/k2_q8.txt; PY=~/.venvs/vllm/bin/python; BIN=~/llama.cpp/build-cuda/bin
H=runs/sft/k2-ordI; F16=$H/ft-f16.gguf
echo "== k2 ordI q4 mix $(date)" | tee -a $R
[ -f $F16 ] || { CUDA_VISIBLE_DEVICES=1 $PY distill/merge_agent_lora.py --base runs/sft/k2-r16n/lora/epoch0 --adapter $H/lora/epoch0 --quant Q8_0 \
  --converter scripts/convert_k2_gguf.py --keep-f16 --out $H/tmpq8.gguf --tmp $H/tmp > logs/gguf_k2-ordI-f16.log 2>&1 \
  && mv $H/tmpq8-f16.gguf $F16 && rm -rf $H/tmp $H/tmpq8.gguf || { echo "ordI f16 failed" | tee -a $R; exit 1; }; }
# calibration: 300 training rows (no held-out session), rendered as plain chat text
python3 - <<'P'
import json, random
rows = open('data/train/agent_sft_rows_v8strict.jsonl', encoding='utf-8').read().splitlines()
out = []
for r in random.Random(0).sample(rows, 300):
    out.append('\n'.join(m['content'] for m in json.loads(r)['messages']))
open('/dev/shm/k2_calib.txt', 'w', encoding='utf-8').write('\n\n'.join(out))
P
CUDA_VISIBLE_DEVICES=1 $BIN/llama-imatrix -m $F16 -f /dev/shm/k2_calib.txt -o $H/imatrix.dat -c 2048 -ngl 99 > logs/imatrix_k2-ordI.log 2>&1 || { echo "imatrix failed" | tee -a $R; exit 1; }
mkdir -p runs/sft/k2-ordI-q4e8 runs/sft/k2-ordI-q4km
$BIN/llama-quantize --token-embedding-type q8_0 --output-tensor-type q8_0 $F16 runs/sft/k2-ordI-q4e8/ft-q8_0.gguf Q4_0 > logs/q_q4e8.log 2>&1 || { echo "q4e8 failed" | tee -a $R; exit 1; }
$BIN/llama-quantize --imatrix $H/imatrix.dat $F16 runs/sft/k2-ordI-q4km/ft-q8_0.gguf Q4_K_M > logs/q_q4km.log 2>&1 || { echo "q4km failed" | tee -a $R; exit 1; }
ls -l runs/sft/k2-ordI-q4e8/ft-q8_0.gguf runs/sft/k2-ordI-q4km/ft-q8_0.gguf | tee -a $R
until grep -q "K2 ORDI Q4P DONE" $R; do sleep 60; done
curl -sf localhost:8700/v1/models >/dev/null || { source <(sed -n '/^judge_up()/,/^}/p' $S/r13.sh); judge_up 8; }
bash $S/eval_h38.sh k2-ordI-q4e8 & A=$!
bash $S/eval_h38_b.sh k2-ordI-q4km & B=$!
wait $A $B
for T in k2-ordI-q4e8 k2-ordI-q4km; do python3 - $T <<'P' | tee -a $R
import json,glob,sys
def sec(t):
    s=0
    for x in t.split(':'): s=s*60+int(x)
    return s
T=sys.argv[1]; n=o=0
for f in glob.glob(f'runs/student/h38-{T}/*.json'):
    last=-1
    for x in json.load(open(f))['notes']:
        try: s=sec(x['ts'])
        except Exception: continue
        n+=1; o+=s<last-60; last=max(last,s)
print(f'order h38-{T}: {n} notes, backward {o/max(n,1):.1%}')
P
done
echo "K2 ORDI Q4MIX DONE $(date)" | tee -a $R
