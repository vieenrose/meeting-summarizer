#!/usr/bin/env bash
# Prose pass after ms_retrain: teach the end-of-meeting prose to pick what a human editor kept.
#  1. teacher (Qwen3.8-27B) writes the prose from each train-episode journal, with the human summary's key
#     points as hidden priorities (the row keeps VoxSumDroid's plain prompt)
#  2. judge each prose sentence against the notes; keep only fully supported proses (build_convert_sft filters)
#  3. short pass on k2-ms / e4bms / e2bms: ms prose rows + earlier prose rows + agent rows (no forgetting)
#  4. re-evaluate on ms14 (+ IVOD regression) with the same chain
set -uo pipefail
export PYTHONPATH=/tmp/claude-1001/-home-luigi-meeting-summarizer/6312b033-6664-4ef1-aef7-ef197e440822/scratchpad/stub
export PATH=$HOME/.venvs/litertlm/bin:$PATH
cd /home/luigi/meeting-summarizer; R=reports/moneyshow.txt; PY=~/.venvs/vllm/bin/python
until grep -q "MS RETRAIN DONE" $R && grep -qE "E4B REDO DONE|gptq failed again" $R; do sleep 120; done
pkill -f "[s]erved-model-name judge"; sleep 30
echo "== prose pass start $(date)" | tee -a $R
ART=~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer; srv=()
for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g ~/ninfer/build/apps/ninfer-serve $ART --host 127.0.0.1 --port 812$g --max-context 32768 \
    --kv-capacity auto --max-concurrency 4 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/ninfer_msp_$g.log 2>&1 &
  srv+=($!)
done
for g in 0 1; do until curl -sf localhost:812$g/v1/models >/dev/null; do sleep 5; done; done
python3 distill/convert_targets.py --journals runs/teacher/rt-q38-v5-ms-train --urls http://127.0.0.1:8120/v1,http://127.0.0.1:8121/v1 \
  --guide data/moneyshow/targets --out runs/teacher/conv-ms-guided --parallel 8 2>&1 | tail -1 | tee -a $R
kill "${srv[@]}"; sleep 30
~/.venvs/cu13/bin/python -m vllm.entrypoints.openai.api_server --model bahadirakdemir/gemma-4-31B-it-text-fp8 --served-model-name judge \
  --tensor-parallel-size 2 --max-model-len 24000 --gpu-memory-utilization 0.85 --max-num-seqs 8 --port 8700 > logs/judge_msp.log 2>&1 &
JU=$!; until curl -sf localhost:8700/v1/models >/dev/null; do sleep 15; done
python3 eval/judge_prose_notes.py --dir runs/teacher/conv-ms-guided --judge-url http://127.0.0.1:8700/v1 \
  --out reports/judge_prose_notes_conv-ms-guided.json 2>&1 | tail -1 | tee -a $R
kill $JU; sleep 20
python3 distill/build_convert_sft.py --targets runs/teacher/conv-ms-guided --judged reports/judge_prose_notes_conv-ms-guided.json \
  --out data/train/ms_prose_rows.jsonl | tee -a $R
python3 - <<'P' | tee -a $R
import random
L = lambda f: open(f, encoding='utf-8').read().splitlines()
p = [l for l in L('data/train/ms_prose_rows.jsonl') if '"kind": "prose"' in l]
t = [l for l in L('data/train/ms_prose_rows.jsonl') if '"kind": "title"' in l]
old = random.Random(0).sample(L('data/train/rft_prose_rows.jsonl'), min(238, len(p)))
ag = random.Random(2).sample(L('data/train/agent_sft_rows_ms_mix.jsonl'), 2 * len(p))
rows = p + t + old + ag; random.Random(3).shuffle(rows)
open('data/train/ms_prose_mix.jsonl', 'w', encoding='utf-8').write('\n'.join(rows) + '\n')
print(f'prose mix: {len(p)} ms prose + {len(t)} titles + {len(old)} older prose + {len(ag)} agent = {len(rows)}')
P
MIX=data/train/ms_prose_mix.jsonl
# K2
k2=runs/sft/k2-msp
# k2-ms (plain SFT on teacher rows after the DPO rounds) lost to r16n on both IVOD and moneyshow, so K2 starts
# from r16n again and learns only the conversion turns (no agent rows), at a low rate
grep -v '"kind": "agent"' $MIX | grep '"kind"' > data/train/ms_prose_only.jsonl
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -m torch.distributed.run --nproc_per_node 2 --master_port 29576 distill/sft_agent.py \
  --base runs/sft/k2-r16n/lora/epoch0 --template k2-nothink --full --lr 1e-6 --epochs 1 --accum 8 --rows data/train/ms_prose_only.jsonl --out $k2/lora > logs/sft_k2-msp.log 2>&1 \
  && $PY distill/merge_agent_lora.py --base runs/sft/k2-r16n/lora/epoch0 --adapter $k2/lora/epoch0 --quant Q8_0 \
       --converter scripts/convert_k2_gguf.py --out $k2/ft-q8_0.gguf --tmp $k2/tmp > logs/gguf_k2-msp.log 2>&1 && rm -rf $k2/tmp \
  || echo "k2-msp failed" | tee -a $R
# E4B, E2B (continue from the moneyshow adapters)
mobile() { local T=$1 B=$2 L=$3 U=$4 G=$5
  CUDA_VISIBLE_DEVICES=0,1 $PY -m torch.distributed.run --nproc_per_node 2 --master_port 29553 distill/sft_mobile_qat.py --base $B \
    --init-lora $L --rows $MIX --epochs 1 --lr 3e-5 --weight-fq off --out runs/sft/$T > logs/sft_$T.log 2>&1 || { echo "$T sft failed" | tee -a $R; return 1; }
  CUDA_VISIBLE_DEVICES=0 $PY distill/gptq_mobile.py --base $B --lora runs/sft/$T/epoch0/qat_lora.safetensors --damp 0.001 $G \
    --out /dev/shm/gptq-$T > logs/gptq_$T.log 2>&1 || { echo "$T gptq failed" | tee -a $R; return 1; }
  LITERT_UNPACKED=$U /dev/shm/ltvenv/bin/python distill/inject_litertlm.py --mobile /dev/shm/gptq-$T --activation-type fp32 --no-prefill-1024 \
    --tflite-out /dev/shm/${T}_main.tflite --out /dev/shm/$T.litertlm 2>&1 | tail -1
  /dev/shm/ltvenv/bin/python /dev/shm/litertlm-fork/contrib/mobile_fused_attention/python/rewrite_mobile_attention.py /dev/shm/${T}_main.tflite /dev/shm/${T}_fused.tflite 2>&1 | tail -1
  rm -rf /dev/shm/${T}_main.tflite /dev/shm/$T.litertlm; }
mobile e4bmsp /dev/shm/mobile4-tf runs/sft/e4bms/epoch0/qat_lora.safetensors /dev/shm/ltunpack/google4 "--group 6"
mobile e2bmsp unsloth/gemma-4-E2B-it-qat-mobile runs/sft/e2bms/epoch0/qat_lora.safetensors /dev/shm/ltunpack/google ""
# evaluation
DEPLOY4K="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096"
nohup ~/.venvs/cu13/bin/python -m vllm.entrypoints.openai.api_server --model bahadirakdemir/gemma-4-31B-it-text-fp8 --served-model-name judge \
  --tensor-parallel-size 2 --max-model-len 24000 --gpu-memory-utilization 0.62 --max-num-seqs 8 --port 8700 > logs/judge_dev.log 2>&1 &
J="--judge-url http://127.0.0.1:8700/v1"
judge() { local tag=$1 S=$2 TX=$3 GD=$4 out=runs/student/$1
  until curl -sf localhost:8700/v1/models >/dev/null; do sleep 15; done
  python3 eval/section_precision.py --candidate $out --split $S --transcripts $TX $J --out reports/section_precision_$tag.json 2>&1 | tail -2
  python3 eval/judge_prose_tx.py --candidate $out $J --judge-model judge --split $S --transcripts $TX --out reports/judge_prose_tx_$tag.json 2>&1 | tail -1
  python3 eval/judge_prose.py --candidate $out $J --judge-model judge --split $S --gold $GD --out reports/judge_prose_$tag.json 2>&1 | tail -1
  python3 eval/minutes_report.py --run $tag --gold $GD 2>&1 | tail -3; }
K2ENV="SERVER_ARGS=--skip-chat-parsing --chat-template-file $PWD/templates/k2_nothink.jinja"
{ if [ -f $k2/ft-q8_0.gguf ]; then
    echo "== K2 h38 k2-msp"; env "$K2ENV" STUDENT_CTX=24576 MODEL=$PWD/$k2/ft-q8_0.gguf PREFIX=h38 SPLIT=data/split_rt_heldout38.json \
      bash scripts/rt_dev.sh k2-msp $DEPLOY4K 2>&1 | tail -9
    echo "== K2 ms14 k2-msp"; env "$K2ENV" STUDENT_CTX=24576 MODEL=$PWD/$k2/ft-q8_0.gguf PREFIX=ms SPLIT=data/split_moneyshow.json \
      TRANSCRIPTS=data/moneyshow/transcripts GOLD=runs/v2/ms-gold bash scripts/rt_dev.sh k2-msp $DEPLOY4K 2>&1 | tail -9
    kill $(cat logs/dev_student.pid) 2>/dev/null; fi
  for spec in "e4bmsp /dev/shm/e4bfin.dir" "e2bmsp /dev/shm/e2bfin.dir"; do set -- $spec
    [ -f /dev/shm/$1_fused.tflite ] || { echo "skip $1"; continue; }
    for ev in "q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000" "ms data/split_moneyshow.json data/moneyshow/transcripts runs/v2/ms-gold"; do
      set -- $1 $2 $ev; echo "== $3 $1"
      env PREFIX=$3 SPLIT=$4 TR=$5 bash scripts/mfa_quick.sh $1 $2 /dev/shm/$1_fused.tflite /dev/shm/mfa/$1.wcache 4096 4 9391 "$DEPLOY4K" | tail -2
      judge $3-$1 $4 $5 $6; set -- $1 $2; done
  done; } | tee -a $R
pkill -f "[s]erved-model-name judge"; echo "MS PROSE DONE $(date)" | tee -a $R
