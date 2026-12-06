#!/usr/bin/env bash
# 2026-10-15 12:10: the GPUs idle while night_r3 part A runs on CPU, so arm RC2 moves forward: build the RC2 rows
# (judge up), pause the judge (logs/judge_paused makes ChatClient wait instead of failing), train + export RC2 on
# both GPUs, judge back. Replaces night_r3 part B (its parent shell is stopped; part A lanes keep running): after
# part A, laneB RC2 on the three domains. OPD lanes are scripts/opd_eval.sh.
set -uo pipefail
cd /home/luigi/meeting-summarizer; R=reports/night_r3.txt; PY=~/.venvs/vllm/bin/python
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
J="--judge-url http://127.0.0.1:8700/v1 --judge-model judge"; REC="--rec runs/v2/ms-gold-rec-dev"
S5="--list-cap 30 --list-frac 1.0 --no-overview"
DEPLOY4K="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096"
log() { echo "$(date +%H:%M) $*" | tee -a $R; }
judge_up() { until curl -sf localhost:8700/v1/models >/dev/null; do sleep 15; done; }
judge_start() { nohup ~/.venvs/cu13/bin/python -m vllm.entrypoints.openai.api_server --model bahadirakdemir/gemma-4-31B-it-text-fp8 \
  --served-model-name judge --tensor-parallel-size 2 --max-model-len 24000 --gpu-memory-utilization 0.85 --max-num-seqs 8 --port 8700 \
  > logs/judge_night_r3.log 2>&1 & judge_up; }
serve() { nohup python3 eval/mfa_server.py --dir $2 --main $3 --fused --weight-cache $4 --ctx 4096 --workers 3 --threads 8 --port $5 \
    --log-prefix logs/mfa_$1 > logs/mfa_server_$1.log 2>&1 & echo $!
  until grep -qE "ready|failed" logs/mfa_server_$1.log; do sleep 3; done; }
# set: prefix split transcripts gold goldflag
MS="msdev data/split_msdev.json data/moneyshow/transcripts runs/v2/ms-gold-dev --rec=runs/v2/ms-gold-rec-dev"
Q12="q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000 --gold=runs/v2/w4000"
ALI="ali20 data/split_ali20.json data/alimeeting/transcripts runs/v2/ali-gold --gold=runs/v2/ali-gold"
score() { # name journals split gold goldflag pp tg
  local t=$1 Jr=$2 SP=$3 G=$4 GF=$5 o=runs/convert/$1
  { python3 eval/prose_dir.py $o $Jr runs/student/$t $t
    python3 eval/judge_prose.py --units --candidate runs/student/$t $J --split $SP --gold $G --out reports/judge_prose_$t.json 2>&1 | tail -1
    python3 eval/summary_metrics.py --report reports/judge_prose_$t.json ${GF/=/ } --journals $Jr --convert $o --phone-pp $6 --phone-tg $7
    python3 eval/judge_prose_notes.py --dir $o $J --out reports/judge_prose_notes_$t.json 2>&1 | tail -1; } > logs/$t.res 2>&1
  cat logs/$t.res >> $R; }
s5() { # name journals port set... pp tg baseline-report
  local t=$1 Jr=$2 PORT=$3 PFX=$4 SP=$5 TR=$6 G=$7 GF=$8 PP=$9 TG=${10} B=${11}
  [ -d $Jr ] || { log "$t: no journals $Jr"; return; }
  python3 distill/convert_targets.py --journals $Jr --only $SP --urls http://127.0.0.1:$PORT/v1 --model x --parallel 3 \
    --max-journal-chars 3900 --segment-min 20 --dense-list 500 $S5 --out runs/convert/$t > logs/$t.log 2>&1; rc=$?
  n=$(ls runs/convert/$t/*.json 2>/dev/null | wc -l); [ $rc = 0 ] || log "$t: convert rc=$rc files=$n"
  score $t $Jr $SP $G "$GF" $PP $TG
  python3 eval/judge_prose_tx.py --candidate runs/student/$t $J --split $SP --transcripts $TR --out reports/judge_prose_tx_$t.json 2>&1 | tail -1 | tee -a $R
  [ -f reports/judge_prose_$B.json ] && python3 eval/paired_bootstrap.py --a reports/judge_prose_$B.json --b reports/judge_prose_$t.json \
    $([ $PFX = msdev ] && echo $REC) | tee -a $R; }

train() { # tag gpu base init-lora rows extra
  CUDA_VISIBLE_DEVICES=$2 $PY distill/sft_mobile_qat.py --base $3 --init-lora $4 --rows $5 --accum 16 --weight-fq off $6 \
    --out runs/sft/$1 > logs/sft_$1.log 2>&1 || log "$1 sft failed"
  log "$1 $(grep 'val loss' logs/sft_$1.log | tail -2 | tr '\n' ' ')"; }
export_() { # tag gpu base unpacked gptq-extra epoch
  local T=$1 L=runs/sft/$1/epoch$6/qat_lora.safetensors
  [ -f $L ] || { log "$T: no lora"; return 1; }
  CUDA_VISIBLE_DEVICES=$2 $PY distill/gptq_mobile.py --base $3 --lora $L --damp 0.001 $5 \
    --out runs/mobile/gptq-$T > logs/gptq_$T.log 2>&1 || { log "$T gptq failed"; return 1; }
  LITERT_UNPACKED=$4 /dev/shm/ltvenv/bin/python distill/inject_litertlm.py --litert-lm $HOME/.venvs/litertlm/bin/litert-lm --mobile runs/mobile/gptq-$T --activation-type fp32 \
    --no-prefill-1024 --tflite-out runs/mobile/${T}_main.tflite --out runs/mobile/$T.litertlm > logs/inject_$T.log 2>&1 || { log "$T inject failed"; return 1; }
  /dev/shm/ltvenv/bin/python /dev/shm/litertlm-fork/contrib/mobile_fused_attention/python/rewrite_mobile_attention.py \
    runs/mobile/${T}_main.tflite runs/mobile/${T}_fused.tflite > logs/fuse_$T.log 2>&1 || { log "$T fuse failed"; return 1; }
  rm -f runs/mobile/${T}_main.tflite runs/mobile/$T.litertlm; rm -rf runs/mobile/$T.litertlm.dir; log "$T exported"; }
laneB() { # V arm dir port pp tg
  local V=$1 T=$1$2 DIR=$3 PORT=$4 PP=$5 TG=$6
  [ -f runs/mobile/${T}_fused.tflite ] || { log "$T: no engine"; return; }
  for S in "$MS" "$Q12" "$ALI"; do read PFX SP TR G GF <<< "$S"
    log "== $T $PFX reading"
    env PREFIX=$PFX SPLIT=$SP TR=$TR PP=$PP TG=$TG bash scripts/mfa_quick.sh $T $DIR runs/mobile/${T}_fused.tflite runs/mobile/$T.wcache 4096 3 $PORT "$DEPLOY4K --notes-per-window 8" | tail -1 | tee -a $R
    python3 eval/judge_prose_tx.py --candidate runs/student/$PFX-$T $J --split $SP --transcripts $TR --out reports/judge_prose_tx_$PFX-$T.json 2>&1 | tail -1 | tee -a $R
    local p=$(serve $T $DIR runs/mobile/${T}_fused.tflite runs/mobile/$T.wcache $PORT); grep -q failed logs/mfa_server_$T.log && { log "$T serve failed"; return; }
    B=s5-$PFX-${V}RC; [ $PFX = msdev ] && B=r2-$V-S5
    s5 s5-$PFX-$T runs/student/$PFX-$T $PORT $S $PP $TG $B
    kill $p; wait $p 2>/dev/null
  done
  log "LANE DONE $T"; }

T="--targets runs/convert/haiku30-rt-q38-v5-ms-train runs/convert/haiku30-rt-q38-v5 runs/convert/haiku30-onpol-ft-ep0 runs/convert/haiku30-onp-e4bv8s"
judge_up; log "== RC2 now: build rows"
$PY distill/build_dense_sft.py $T --out data/train/dense_conv_rows_rc2.jsonl $J --parallel 16 \
  --ms-reading data/train/agent_sft_rows_ms_c8.jsonl --ms-reading-weight 2 --replay-reading-only \
  --mix data/train/dense_mix_RC2.jsonl > logs/build_dense_RC2.log 2>&1; tail -3 logs/build_dense_RC2.log | tee -a $R
[ -s data/train/dense_mix_RC2.jsonl ] || { log "RC2 mix missing; RC2 DONE"; exit 1; }
touch logs/judge_paused
JP=$(pgrep -f "[s]erved-model-name judge" | head -1); [ -n "$JP" ] && kill $JP
gpu_free() { [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>3000' | wc -l) = 0 ]; }
for i in $(seq 60); do gpu_free && break; sleep 10; done
if ! gpu_free; then
  for q in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do grep -qa "vllm\|EngineCore" /proc/$q/cmdline 2>/dev/null && kill $q; done
  for i in $(seq 30); do gpu_free && break; sleep 10; done
fi
if gpu_free; then
  log "GPUs free for RC2"
  ( train e4bRC2 0 /dev/shm/mobile4-tf runs/sft/e4bRC/epoch0/qat_lora.safetensors data/train/dense_mix_RC2.jsonl "--epochs 1 --lr 3e-5"
    export_ e4bRC2 0 /dev/shm/mobile4-tf /dev/shm/ltunpack/google4 "--group 6" 0 ) & PB1=$!
  ( train e2bRC2 1 unsloth/gemma-4-E2B-it-qat-mobile runs/sft/e2bRC/epoch0/qat_lora.safetensors data/train/dense_mix_RC2.jsonl "--epochs 1 --lr 3e-5"
    export_ e2bRC2 1 unsloth/gemma-4-E2B-it-qat-mobile /dev/shm/ltunpack/google "" 0 ) & PB2=$!
  wait $PB1; wait $PB2
else
  log "GPUs still busy after judge stop: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"
fi
judge_start; rm -f logs/judge_paused; log "judge back"
while kill -0 2153987 2>/dev/null || kill -0 2153988 2>/dev/null; do sleep 120; done
log "PART A DONE"
( laneB e4b RC2 /dev/shm/e4bfin.dir 9396 43 4.1 ) & PB1=$!
( laneB e2b RC2 /dev/shm/e2bfin.dir 9397 34.6 7.0 ) & PB2=$!
wait $PB1; wait $PB2
log "NIGHT R3 DONE"
