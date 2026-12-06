#!/usr/bin/env bash
# E4B redo after /dev/shm filled during GPTQ: reuse the trained adapter runs/sft/e4bms
set -uo pipefail
export PYTHONPATH=/tmp/claude-1001/-home-luigi-meeting-summarizer/6312b033-6664-4ef1-aef7-ef197e440822/scratchpad/stub
export PATH=$HOME/.venvs/litertlm/bin:$PATH
cd /home/luigi/meeting-summarizer; R=reports/moneyshow.txt; PY=~/.venvs/vllm/bin/python; T=e4bms
until grep -q "MS RETRAIN DONE" $R; do sleep 60; done
DEPLOY4K="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096"
pkill -f "[s]erved-model-name judge"; sleep 30
CUDA_VISIBLE_DEVICES=0 $PY distill/gptq_mobile.py --base /dev/shm/mobile4-tf --lora runs/sft/$T/epoch0/qat_lora.safetensors --damp 0.001 --group 6 \
  --out /dev/shm/gptq-$T > logs/gptq_$T.log 2>&1 || { echo "$T gptq failed again" | tee -a $R; exit 1; }
grep "val loss" logs/gptq_$T.log | tail -1 | tee -a $R
LITERT_UNPACKED=/dev/shm/ltunpack/google4 /dev/shm/ltvenv/bin/python distill/inject_litertlm.py --mobile /dev/shm/gptq-$T \
  --activation-type fp32 --no-prefill-1024 --tflite-out /dev/shm/${T}_main.tflite --out /dev/shm/$T.litertlm 2>&1 | tail -1 | tee -a $R
/dev/shm/ltvenv/bin/python /dev/shm/litertlm-fork/contrib/mobile_fused_attention/python/rewrite_mobile_attention.py /dev/shm/${T}_main.tflite /dev/shm/${T}_fused.tflite 2>&1 | tail -1
rm -f /dev/shm/${T}_main.tflite
# E2B: GPTQ finished in ms_retrain, inject/fuse failed there (litert-lm not on PATH)
if [ ! -f /dev/shm/e2bms_fused.tflite ]; then
LITERT_UNPACKED=/dev/shm/ltunpack/google /dev/shm/ltvenv/bin/python distill/inject_litertlm.py --mobile /dev/shm/gptq-e2bms \
  --activation-type fp32 --no-prefill-1024 --tflite-out /dev/shm/e2bms_main.tflite --out /dev/shm/e2bms.litertlm 2>&1 | tail -1 | tee -a $R
/dev/shm/ltvenv/bin/python /dev/shm/litertlm-fork/contrib/mobile_fused_attention/python/rewrite_mobile_attention.py /dev/shm/e2bms_main.tflite /dev/shm/e2bms_fused.tflite 2>&1 | tail -1
rm -rf /dev/shm/e2bms_main.tflite /dev/shm/e2bms.litertlm /dev/shm/e2bms.litertlm.dir; fi
nohup ~/.venvs/cu13/bin/python -m vllm.entrypoints.openai.api_server --model bahadirakdemir/gemma-4-31B-it-text-fp8 --served-model-name judge \
  --tensor-parallel-size 2 --max-model-len 24000 --gpu-memory-utilization 0.85 --max-num-seqs 8 --port 8700 > logs/judge_dev.log 2>&1 &
J="--judge-url http://127.0.0.1:8700/v1"
ev() { local P=$1 S=$2 TX=$3 GD=$4 T=${5:-e4bms} D=${6:-/dev/shm/e4bfin.dir}; local tag=$1-$T out=runs/student/$1-$T
  env PREFIX=$P SPLIT=$S TR=$TX bash scripts/mfa_quick.sh $T $D /dev/shm/${T}_fused.tflite /dev/shm/mfa/$T.wcache 4096 4 9391 "$DEPLOY4K" | tail -2
  until curl -sf localhost:8700/v1/models >/dev/null; do sleep 15; done
  python3 eval/section_precision.py --candidate $out --split $S --transcripts $TX $J --out reports/section_precision_$tag.json 2>&1 | tail -2
  python3 eval/judge_prose_tx.py --candidate $out $J --judge-model judge --split $S --transcripts $TX --out reports/judge_prose_tx_$tag.json 2>&1 | tail -1
  python3 eval/judge_prose.py --candidate $out $J --judge-model judge --split $S --gold $GD --out reports/judge_prose_$tag.json 2>&1 | tail -1
  python3 eval/minutes_report.py --run $tag --gold $GD 2>&1 | tail -3; }
{ echo "== q12 $T"; ev q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000
  echo "== ms14 $T"; ev ms data/split_moneyshow.json data/moneyshow/transcripts runs/v2/ms-gold
  if [ -f /dev/shm/e2bms_fused.tflite ]; then
    echo "== q12 e2bms"; ev q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000 e2bms /dev/shm/e2bfin.dir
    echo "== ms14 e2bms"; ev ms data/split_moneyshow.json data/moneyshow/transcripts runs/v2/ms-gold e2bms /dev/shm/e2bfin.dir; fi; } | tee -a $R
pkill -f "[s]erved-model-name judge"; echo "E4B REDO DONE $(date)" | tee -a $R
