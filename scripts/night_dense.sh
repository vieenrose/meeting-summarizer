#!/usr/bin/env bash
# Night 2026-10-13: dense-list conversion FT for E2B / E4B mobile, gated by Phase 0 (reports/night_plan_2026-10-13.md).
#  1. Haiku targets (distill/haiku_list_targets.py, already running) -> judge filter -> rows (distill/build_dense_sft.py)
#  2. wait for Phase 0 MS-dev results; GATE: train only if the teacher-notes dense list beats the student-notes dense
#     list by >= 0.08 recall for at least one model (conversion is then a real bottleneck, plan_dense §0c)
#  3. judge off; E4B on GPU 0 and E2B on GPU 1 (LoRA from v1, lr 5e-5, 1 epoch, same effective batch as nproc 2)
#  4. GPTQ -> inject -> fuse, all outputs on disk (runs/mobile)
#  5. judge on; conversion-only eval on the frozen v1 MS-dev / q12 journals (same metrics as Phase 0), then
#     end-to-end MS-dev reading + dense conversion, then q12 reading regression
set -uo pipefail
cd /home/luigi/meeting-summarizer; R=reports/night_dense.txt; PY=~/.venvs/vllm/bin/python
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub PATH=$HOME/.venvs/litertlm/bin:$PATH
J="--judge-url http://127.0.0.1:8700/v1 --judge-model judge"
MIX=data/train/dense_mix.jsonl
DEPLOY4K="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096"
log() { echo "$(date +%H:%M) $*" | tee -a $R; }
judge_up() { until curl -sf localhost:8700/v1/models >/dev/null; do sleep 15; done; }
judge_start() { nohup ~/.venvs/cu13/bin/python -m vllm.entrypoints.openai.api_server --model bahadirakdemir/gemma-4-31B-it-text-fp8 \
  --served-model-name judge --tensor-parallel-size 2 --max-model-len 24000 --gpu-memory-utilization 0.85 --max-num-seqs 8 --port 8700 \
  > logs/judge_night.log 2>&1 & judge_up; }

# 1. targets -> rows (the judge is up during Phase 0)
until grep -q "HAIKU DONE" logs/haiku_gen.log; do sleep 60; done
log "haiku targets: $(ls runs/convert/haiku-*/ | grep -c json) files"
judge_up
python3 distill/build_dense_sft.py --targets runs/convert/haiku-rt-q38-v5-ms-train runs/convert/haiku-rt-q38-v5 \
  runs/convert/haiku-onpol-ft-ep0 runs/convert/haiku-onp-e4bv8s --out data/train/dense_conv_rows.jsonl $J --parallel 16 \
  --mix $MIX > logs/build_dense_sft.log 2>&1; tail -12 logs/build_dense_sft.log | tee -a $R

# 2. gate on Phase 0 MS-dev
until grep -q "P0 DENSE DONE\|serve failed" reports/p0_dense.txt; do sleep 120; done
rec() { grep -h "^reports/judge_prose_$1.json" logs/$1.res | sed 's/.*recall \([0-9.]*\).*/\1/'; }
GO=0
for M in e4b e2b; do
  s=$(rec p0-$M-msdev-dense500); t=$(rec p0-$M-msdevT-dense500)
  log "gate $M: student-notes dense recall ${s:-?}, teacher-notes dense recall ${t:-?}"
  python3 -c "import sys; sys.exit(0 if float('${t:-0}') - float('${s:-0}') >= 0.08 else 1)" && GO=1
done
if [ $GO = 0 ]; then log "GATE: conversion is not the bottleneck (gap < 0.08 for both); no training tonight"; log "NIGHT DONE"; exit 0; fi

# 3. train, one model per GPU
pkill -f "[s]erved-model-name judge"; sleep 30
train() { # tag gpu base init-lora
  CUDA_VISIBLE_DEVICES=$2 $PY distill/sft_mobile_qat.py --base $3 --init-lora $4 --rows $MIX --epochs 1 --lr 5e-5 --accum 16 \
    --weight-fq off --out runs/sft/$1 > logs/sft_$1.log 2>&1 || log "$1 sft failed"
  grep "val loss" logs/sft_$1.log | tail -1 | sed "s/^/$1 /" | tee -a $R; }
train e4bdl 0 /dev/shm/mobile4-tf runs/sft/mobile4/lora-v1s1/epoch0/qat_lora.safetensors &
train e2bdl 1 unsloth/gemma-4-E2B-it-qat-mobile runs/sft/mobile/lora-kd11/epoch0/qat_lora.safetensors &
wait
# 4. export to disk
mkdir -p runs/mobile
export_() { # tag gpu base unpacked gptq-extra
  local T=$1
  [ -f runs/sft/$T/epoch0/qat_lora.safetensors ] || return 1
  CUDA_VISIBLE_DEVICES=$2 $PY distill/gptq_mobile.py --base $3 --lora runs/sft/$T/epoch0/qat_lora.safetensors --damp 0.001 $5 \
    --out runs/mobile/gptq-$T > logs/gptq_$T.log 2>&1 || { log "$T gptq failed"; return 1; }
  grep "val loss" logs/gptq_$T.log | tail -1 | sed "s/^/$T /" | tee -a $R
  LITERT_UNPACKED=$4 /dev/shm/ltvenv/bin/python distill/inject_litertlm.py --mobile runs/mobile/gptq-$T --activation-type fp32 \
    --no-prefill-1024 --tflite-out runs/mobile/${T}_main.tflite --out runs/mobile/$T.litertlm > logs/inject_$T.log 2>&1 || { log "$T inject failed"; return 1; }
  /dev/shm/ltvenv/bin/python /dev/shm/litertlm-fork/contrib/mobile_fused_attention/python/rewrite_mobile_attention.py \
    runs/mobile/${T}_main.tflite runs/mobile/${T}_fused.tflite > logs/fuse_$T.log 2>&1 || { log "$T fuse failed"; return 1; }
  rm -f runs/mobile/${T}_main.tflite; rm -rf runs/mobile/$T.litertlm.dir; log "$T exported"; }
export_ e4bdl 0 /dev/shm/mobile4-tf /dev/shm/ltunpack/google4 "--group 6" &
export_ e2bdl 1 unsloth/gemma-4-E2B-it-qat-mobile /dev/shm/ltunpack/google "" &
wait
judge_start

# 5. eval
conv() { # tag model-dir journals split gold pp tg name
  local T=$1 DIR=$2 Jr=$3 SP=$4 G=$5 PP=$6 TG=$7 name=$8 t=nd-$1-$8 o
  o=runs/convert/$t
  python3 distill/convert_targets.py --journals $Jr --only $SP --urls http://127.0.0.1:9392/v1 --model $T --parallel 3 \
    --max-journal-chars 3900 --segment-min 20 --dense-list 500 --out $o > logs/$t.log 2>&1
  { tail -1 logs/$t.log; python3 eval/prose_dir.py $o $Jr runs/student/$t $t
    python3 eval/judge_prose.py --units --candidate runs/student/$t $J --split $SP --gold $G --out reports/judge_prose_$t.json 2>&1 | tail -1
    if [ $G = runs/v2/ms-gold-dev ]; then GOLD="--rec runs/v2/ms-gold-rec-dev"; else GOLD="--gold $G"; fi
    python3 eval/summary_metrics.py --report reports/judge_prose_$t.json $GOLD --journals $Jr --convert $o --phone-pp $PP --phone-tg $TG
    python3 eval/judge_prose_notes.py --dir $o $J --out reports/judge_prose_notes_$t.json 2>&1 | tail -1; } > logs/$t.res 2>&1
  cat logs/$t.res >> $R; }
for m in "e4bdl /dev/shm/e4bfin.dir 43 4.1 e4b" "e2bdl /dev/shm/e2bfin.dir 34.6 7.0 e2b"; do
  read T DIR PP TG V <<< "$m"; [ -f runs/mobile/${T}_fused.tflite ] || continue
  nohup python3 eval/mfa_server.py --dir $DIR --main runs/mobile/${T}_fused.tflite --fused --weight-cache runs/mobile/$T.wcache \
    --ctx 4096 --workers 3 --threads 8 --port 9392 --log-prefix logs/mfa_nd$T > logs/mfa_server_nd$T.log 2>&1 & SP=$!
  until grep -qE "ready|failed" logs/mfa_server_nd$T.log; do sleep 3; done
  grep -q failed logs/mfa_server_nd$T.log && { log "$T serve failed"; continue; }
  log "== $T conversion-only on frozen v1 journals"
  conv $T $DIR runs/student/msdev-${V}v1 data/split_msdev.json runs/v2/ms-gold-dev $PP $TG msdev
  conv $T $DIR runs/student/q12-${V}4k data/split_rt_quick12.json runs/v2/w4000 $PP $TG q12
  kill $SP; wait $SP 2>/dev/null
  log "== $T end-to-end MS-dev (reading + dense conversion)"
  env PREFIX=msdev SPLIT=data/split_msdev.json TR=data/moneyshow/transcripts bash scripts/mfa_quick.sh $T $DIR runs/mobile/${T}_fused.tflite \
    runs/mobile/$T.wcache 4096 3 9392 "$DEPLOY4K" | tail -2 | tee -a $R
  nohup python3 eval/mfa_server.py --dir $DIR --main runs/mobile/${T}_fused.tflite --fused --weight-cache runs/mobile/$T.wcache \
    --ctx 4096 --workers 3 --threads 8 --port 9392 --log-prefix logs/mfa_nd$T > logs/mfa_server_nd$T.log 2>&1 & SP=$!
  until grep -qE "ready|failed" logs/mfa_server_nd$T.log; do sleep 3; done
  conv $T $DIR runs/student/msdev-$T data/split_msdev.json runs/v2/ms-gold-dev $PP $TG msdevE2E
  kill $SP; wait $SP 2>/dev/null
  python3 eval/judge_prose_tx.py --candidate runs/student/msdev-$T $J --split data/split_msdev.json --transcripts data/moneyshow/transcripts \
    --out reports/judge_prose_tx_msdev-$T.json 2>&1 | tail -1 | tee -a $R
done
# q12 reading regression (long, CPU), only if time allows: both models sequentially
for m in "e4bdl /dev/shm/e4bfin.dir" "e2bdl /dev/shm/e2bfin.dir"; do
  read T DIR <<< "$m"; [ -f runs/mobile/${T}_fused.tflite ] || continue
  log "== $T q12 reading regression"
  bash scripts/mfa_quick.sh $T $DIR runs/mobile/${T}_fused.tflite runs/mobile/$T.wcache 4096 4 9391 "$DEPLOY4K" | tail -2 | tee -a $R
  python3 eval/section_precision.py --candidate runs/student/q12-$T --split data/split_rt_quick12.json --transcripts data/v2/transcripts $J \
    --out reports/section_precision_q12-$T.json 2>&1 | tail -2 | tee -a $R
  python3 eval/judge_prose_tx.py --candidate runs/student/q12-$T $J --split data/split_rt_quick12.json --transcripts data/v2/transcripts \
    --out reports/judge_prose_tx_q12-$T.json 2>&1 | tail -1 | tee -a $R
done
log "NIGHT DONE"
