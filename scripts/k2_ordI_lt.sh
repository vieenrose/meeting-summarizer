#!/usr/bin/env bash
# ordI QAT int4 -> LiteRT-LM (dynamic int4 block32, CPU, 4k), h38 eval with the same judge (CPU reading; runs after the GGUF evals).
set -uo pipefail
cd /home/luigi/meeting-summarizer; R=reports/k2_q8.txt
J=/home/luigi/.claude/jobs/6312b033/tmp
until grep -qE "K2 ORDI QAT DONE|ordI qat failed" $R; do sleep 60; done
grep -q "ordI qat failed" $R && exit 1
PYTHONPATH=$J/tfshim /dev/shm/ltvenv/bin/python distill/export_k2_litert.py --checkpoint_path runs/sft/k2-ordI-qat4/lora/epoch0 \
  --output_path runs/lt/k2ordI --output_name_prefix k2-ordI-qat --quantize dynamic_int4_block32 --kv_cache_max_len 4096 \
  --prefill_seq_lens 128 > logs/k2_lt_ordI.log 2>&1 || { echo "ordI lt export failed" | tee -a $R; exit 1; }
TF=$(ls runs/lt/k2ordI/*.tflite | head -1); bash $J/pack_k2.sh k2ordI $TF 2>&1 | tail -2 | tee -a $R
ls -la /dev/shm/litert-models-k2ordI | tee -a $R
until grep -q "K2 ORDI Q4P DONE" $R; do sleep 60; done
source <(sed -n '/^judge_up() {/,/^}/p' /tmp/claude-1001/-home-luigi-meeting-summarizer/6312b033-6664-4ef1-aef7-ef197e440822/scratchpad/r13.sh)
S=/tmp/claude-1001/-home-luigi-meeting-summarizer/6312b033-6664-4ef1-aef7-ef197e440822/scratchpad
curl -sf localhost:8700/v1/models >/dev/null || judge_up 8
nohup ~/.venvs/litertlm/bin/litert-lm serve --port 9379 > logs/lt_serve_k2ordI.log 2>&1 & SP=$!
until curl -sf localhost:9379/v1/models >/dev/null; do sleep 5; done
export TOKENIZER=runs/sft/k2-ordI/lora/epoch0
D="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096"
DEPLOY="$D" PARALLEL=4 bash scripts/lt_eval_ctx.sh k2-ordI-lt "k2ordI,cpu,4096" 2>&1 | tee -a $R
python3 - <<'P' | tee -a $R
import json,glob
def sec(t):
    s=0
    for x in t.split(':'): s=s*60+int(x)
    return s
n=o=0
for f in glob.glob('runs/student/h38-k2-ordI-lt/*.json'):
    last=-1
    for x in json.load(open(f))['notes']:
        try: s=sec(x['ts'])
        except Exception: continue
        n+=1; o+=s<last-60; last=max(last,s)
print(f'order h38-k2-ordI-lt: {n} notes, backward {o/max(n,1):.1%}')
P
kill $SP; kill $(cat $S/judge.pid) 2>/dev/null
echo "K2 ORDI LT DONE $(date)" | tee -a $R
