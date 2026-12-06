#!/usr/bin/env bash
# Moneyshow enrichment: continue each best model on the moneyshow teacher rows + replay of the v8strict rows,
# then evaluate on IVOD (regression) and on the 14 held-out moneyshow episodes (gain; coverage against the
# key points of the human-written summaries, runs/v2/ms-gold).
#   K2-Horizon-0.9B  r16n (full FT)         -> k2-ms      : GGUF Q8_0, llama.cpp, h38 + ms14
#   Gemma-4-E4B      mobile v1 (lora-v1s1)  -> e4bms      : GPTQ + inject + fused, forked engine 4k, q12 + ms14
#   Gemma-4-E2B      mobile v1 (lora-kd11)  -> e2bms      : same, q12 + ms14
# Baselines on ms14: r16n, E4B v1, E2B v1 (their IVOD numbers exist: h38-k2-r16n*, q12-e4b4k, q12-e2b4k).
set -uo pipefail
export PYTHONPATH=${PYTHONPATH:-/tmp/claude-1001/-home-luigi-meeting-summarizer/6312b033-6664-4ef1-aef7-ef197e440822/scratchpad/stub}
cd /home/luigi/meeting-summarizer
R=reports/moneyshow.txt
PY=~/.venvs/vllm/bin/python
MIX=data/train/agent_sft_rows_ms_mix.jsonl
MS_TX=data/moneyshow/transcripts; MS_SPLIT=data/split_moneyshow.json; MS_GOLD=runs/v2/ms-gold
DEPLOY4K="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096"
until grep -q "MS TEACHER DONE" $R; do sleep 60; done
echo "== retrain start $(date)" | tee -a $R

# 1. rows: all moneyshow rows + twice as many v8strict rows (seeded) so IVOD/AliMeeting skills are replayed
python3 - <<'P' | tee -a $R
import json, random
ms = open('data/train/agent_sft_rows_ms.jsonl', encoding='utf-8').read().splitlines()
old = open('data/train/agent_sft_rows_v8strict.jsonl', encoding='utf-8').read().splitlines()
rep = random.Random(0).sample(old, min(len(old), 2 * len(ms)))
rows = ms + rep; random.Random(1).shuffle(rows)
open('data/train/agent_sft_rows_ms_mix.jsonl', 'w', encoding='utf-8').write('\n'.join(rows) + '\n')
print(f'mix rows: {len(ms)} moneyshow + {len(rep)} replay = {len(rows)}')
P

gpu_free() { pkill -f "[s]erved-model-name judge"; kill $(cat logs/dev_student.pid 2>/dev/null) 2>/dev/null; sleep 30; }
gpu_free
# 2. K2: full FT from r16n
k2=runs/sft/k2-ms
[ -f $k2/ft-q8_0.gguf ] || {
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -m torch.distributed.run --nproc_per_node 2 --master_port 29575 \
    distill/sft_agent.py --base runs/sft/k2-r16n/lora/epoch0 --template k2-nothink --full --lr 2e-6 --epochs 1 --accum 8 \
    --rows $MIX --out $k2/lora > logs/sft_k2-ms.log 2>&1 || { echo "k2 sft failed" | tee -a $R; exit 1; }
  grep "val loss" logs/sft_k2-ms.log | tail -2 | tee -a $R
  $PY distill/merge_agent_lora.py --base runs/sft/k2-r16n/lora/epoch0 --adapter $k2/lora/epoch0 --quant Q8_0 \
    --converter scripts/convert_k2_gguf.py --out $k2/ft-q8_0.gguf --tmp $k2/tmp > logs/gguf_k2-ms.log 2>&1 || { echo "k2 gguf failed" | tee -a $R; exit 1; }
  rm -rf $k2/tmp
}
# 3./4. E4B and E2B: float LoRA continued from the published adapter, GPTQ on Google's grid, inject, fuse
mobile() {  # <tag> <base> <init lora> <unpacked google dir> <gptq extra>
  local T=$1 B=$2 L=$3 U=$4 G=$5
  [ -f /dev/shm/${T}_fused.tflite ] && return 0
  CUDA_VISIBLE_DEVICES=0,1 $PY -m torch.distributed.run --nproc_per_node 2 --master_port 29552 distill/sft_mobile_qat.py --base $B \
    --init-lora $L --rows $MIX --epochs 1 --lr 5e-5 --weight-fq off --out runs/sft/$T > logs/sft_$T.log 2>&1 || { echo "$T sft failed" | tee -a $R; return 1; }
  grep "val loss" logs/sft_$T.log | tail -2 | tee -a $R
  CUDA_VISIBLE_DEVICES=0 $PY distill/gptq_mobile.py --base $B --lora runs/sft/$T/epoch0/qat_lora.safetensors --damp 0.001 $G \
    --out /dev/shm/gptq-$T > logs/gptq_$T.log 2>&1 || { echo "$T gptq failed" | tee -a $R; return 1; }
  grep "val loss" logs/gptq_$T.log | tail -1 | tee -a $R
  LITERT_UNPACKED=$U /dev/shm/ltvenv/bin/python distill/inject_litertlm.py --mobile /dev/shm/gptq-$T \
    --activation-type fp32 --no-prefill-1024 --tflite-out /dev/shm/${T}_main.tflite --out /dev/shm/$T.litertlm 2>&1 | tail -1 | tee -a $R
  python3 /dev/shm/litertlm-fork/contrib/mobile_fused_attention/python/rewrite_mobile_attention.py /dev/shm/${T}_main.tflite \
    /dev/shm/${T}_fused.tflite 2>&1 | tail -1
  rm -f /dev/shm/${T}_main.tflite
}
mobile e4bms /dev/shm/mobile4-tf runs/sft/mobile4/lora-v1s1/epoch0/qat_lora.safetensors /dev/shm/ltunpack/google4 "--group 6"
mobile e2bms unsloth/gemma-4-E2B-it-qat-mobile runs/sft/mobile/lora-kd11/epoch0/qat_lora.safetensors /dev/shm/ltunpack/google ""

# 5. evaluation; judge on both GPUs at 0.62 (the K2 student shares GPU 1)
judge() {  # <run tag> <split> <transcripts> <gold>
  local tag=$1 S=$2 TX=$3 GD=$4 out=runs/student/$1 J="--judge-url http://127.0.0.1:8700/v1"
  until curl -sf localhost:8700/v1/models >/dev/null; do sleep 15; done
  python3 eval/section_precision.py --candidate $out --split $S --transcripts $TX $J --out reports/section_precision_$tag.json 2>&1 | tail -2
  python3 eval/judge_prose_tx.py --candidate $out $J --judge-model judge --split $S --transcripts $TX --out reports/judge_prose_tx_$tag.json 2>&1 | tail -1
  python3 eval/judge_prose.py --candidate $out $J --judge-model judge --split $S --gold $GD --out reports/judge_prose_$tag.json 2>&1 | tail -1
  python3 eval/minutes_report.py --run $tag --gold $GD 2>&1 | tail -3
  python3 eval/rt_report.py "$tag" | tail -1
}
nohup ~/.venvs/cu13/bin/python -m vllm.entrypoints.openai.api_server --model bahadirakdemir/gemma-4-31B-it-text-fp8 \
  --served-model-name judge --tensor-parallel-size 2 --max-model-len 24000 --gpu-memory-utilization 0.62 \
  --max-num-seqs 8 --port 8700 > logs/judge_dev.log 2>&1 &
echo $! > logs/judge_dev.pid
K2ENV="SERVER_ARGS=--skip-chat-parsing --chat-template-file $PWD/templates/k2_nothink.jinja"
{ echo "== K2 h38 k2-ms"
  env "$K2ENV" STUDENT_CTX=24576 MODEL=$PWD/$k2/ft-q8_0.gguf PREFIX=h38 SPLIT=data/split_rt_heldout38.json \
    bash scripts/rt_dev.sh k2-ms $DEPLOY4K 2>&1 | tail -9
  for m in k2-ms:$k2 k2-r16n:runs/sft/k2-r16n; do
    echo "== K2 ms14 ${m%%:*}"
    env "$K2ENV" STUDENT_CTX=24576 MODEL=$PWD/${m#*:}/ft-q8_0.gguf PREFIX=ms SPLIT=$MS_SPLIT TRANSCRIPTS=$MS_TX GOLD=$MS_GOLD \
      bash scripts/rt_dev.sh ${m%%:*} $DEPLOY4K 2>&1 | tail -9
  done
  kill $(cat logs/dev_student.pid) 2>/dev/null
} | tee -a $R
# forked engine on the CPU: new models on q12 (IVOD) and ms14; published v1 models on ms14
mq() {  # <prefix> <tag> <unpack dir> <fused> <split> <transcripts> <gold>
  env PREFIX=$1 SPLIT=$5 TR=$6 bash scripts/mfa_quick.sh $2 $3 $4 /dev/shm/mfa/$2.wcache 4096 4 9391 "$DEPLOY4K" | tail -2
  judge $1-$2 $5 $6 $7
}
{ for spec in "e4bms /dev/shm/e4bfin.dir /dev/shm/e4bms_fused.tflite" "e2bms /dev/shm/e2bfin.dir /dev/shm/e2bms_fused.tflite"; do
    set -- $spec
    [ -f $3 ] || { echo "skip $1: no model"; continue; }
    echo "== q12 $1"; mq q12 $1 $2 $3 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000
    echo "== ms14 $1"; mq ms $1 $2 $3 $MS_SPLIT $MS_TX $MS_GOLD
  done
  echo "== ms14 e4bv1"; mq ms e4bv1 /dev/shm/e4bfin.dir /dev/shm/e4b_fused.tflite $MS_SPLIT $MS_TX $MS_GOLD
  echo "== ms14 e2bv1"; mq ms e2bv1 /dev/shm/e2bfin.dir /dev/shm/e2b_fused.tflite $MS_SPLIT $MS_TX $MS_GOLD
} | tee -a $R
echo "MS RETRAIN DONE $(date)" | tee -a $R
