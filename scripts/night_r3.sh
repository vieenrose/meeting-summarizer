#!/usr/bin/env bash
# Night 2026-10-15 = night_r2 + round 3. A: S5 (list-only, cap 30) on q12 / ali20 / MS-dev journals of v1 and RC.
# B: one GPU window (judge paused) for arm OPD (on-policy distillation from Gemma-4-31B, init RC, scripts/opd_score.sh
# data) then arm RC2 (Haiku cap-30 rows + MS reading c8 x2 + replay, init RC); export both; then reading on the three
# domains + S5 + tx, OPD first. OPD arms already trained by scripts/opd_now.sh are skipped.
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

# ---------- A ----------
until grep -q "NIGHT V2C DONE" reports/night_v2.txt && grep -q "ROUND2 SWEEP DONE" reports/round2.txt; do sleep 300; done
judge_up; log "== part A: S5 (list only, cap 30) on q12 / ali20 / MS-dev journals of v1 and RC"
laneA() { # V dir port pp tg v1main v1wcache q12v1
  local V=$1 DIR=$2 PORT=$3 PP=$4 TG=$5
  local p=$(serve ${V}v1s5 $DIR $6 $7 $PORT); grep -q failed logs/mfa_server_${V}v1s5.log && { log "${V}v1 serve failed"; return; }
  s5 s5-q12-${V}v1 $8 $PORT $Q12 $PP $TG p0-$V-q12-dense500
  s5 s5-ali20-${V}v1 runs/student/ali20-${V}v1 $PORT $ALI $PP $TG nv-ali20-${V}v1-d500
  s5 s5-msdev-${V}v1 runs/student/msdev-${V}v1 $PORT $MS $PP $TG p0-$V-msdev-dense500
  kill $p; wait $p 2>/dev/null
  [ -f runs/mobile/${V}RC_fused.tflite ] || return
  p=$(serve ${V}RCs5 $DIR runs/mobile/${V}RC_fused.tflite runs/mobile/${V}RC.wcache $PORT); grep -q failed logs/mfa_server_${V}RCs5.log && { log "${V}RC serve failed"; return; }
  s5 s5-q12-${V}RC runs/student/q12-${V}RC $PORT $Q12 $PP $TG nv-q12-${V}RC-d500
  s5 s5-ali20-${V}RC runs/student/ali20-${V}RC $PORT $ALI $PP $TG nv-ali20-${V}RC-d500
  kill $p; wait $p 2>/dev/null; }
laneA e4b /dev/shm/e4bfin.dir 9396 43 4.1 /dev/shm/e4b_fused.tflite /dev/shm/mfa/e4bv1.wcache runs/student/q12-e4b4k &
PA1=$!
laneA e2b /dev/shm/e2bfin.dir 9397 34.6 7.0 /dev/shm/e2b_fused.tflite /dev/shm/mfa/e2bv1.wcache runs/student/q12-e2b4k &
PA2=$!
wait $PA1 $PA2; log "PART A DONE"

# ---------- B ----------
until grep -q "HAIKU30 DONE" logs/haiku30_gen.log && grep -q "HAIKU30B DONE" logs/haiku30b_gen.log; do sleep 60; done
T="--targets runs/convert/haiku30-rt-q38-v5-ms-train runs/convert/haiku30-rt-q38-v5 runs/convert/haiku30-onpol-ft-ep0 runs/convert/haiku30-onp-e4bv8s"
$PY distill/build_dense_sft.py $T --out data/train/dense_conv_rows_rc2.jsonl $J --parallel 16 \
  --ms-reading data/train/agent_sft_rows_ms_c8.jsonl --ms-reading-weight 2 --replay-reading-only \
  --mix data/train/dense_mix_RC2.jsonl > logs/build_dense_RC2.log 2>&1; tail -3 logs/build_dense_RC2.log | tee -a $R
until grep -q "OPD SCORE DONE" logs/opd_score.log; do sleep 120; done   # teacher scoring needs the judge: before the pause
grep -v "^ *$" logs/opd_score.log | tail -12 | tee -a $R
JP=$(pgrep -f "[s]erved-model-name judge" | head -1); [ -n "$JP" ] && kill $JP
gpu_free() { [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>3000' | wc -l) = 0 ]; }
for i in $(seq 60); do gpu_free && break; sleep 10; done
if ! gpu_free; then   # vLLM TP2 EngineCore children can outlive the API server: kill only vllm processes holding GPU memory
  for q in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do grep -qa "vllm\|EngineCore" /proc/$q/cmdline 2>/dev/null && kill $q; done
  for i in $(seq 30); do gpu_free && break; sleep 10; done
fi
gpu_free || { log "GPUs still busy after judge stop: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' '); NIGHT R3 DONE"; exit 1; }
log "GPUs free for training"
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
OPD="--epochs 2 --lr 5e-5 --val-sessions 1 --kd-weight 1.0 --kd"
( [ -f runs/mobile/e4bOPD_fused.tflite ] || { train e4bOPD 0 /dev/shm/mobile4-tf runs/sft/e4bRC/epoch0/qat_lora.safetensors data/train/opd_mix_e4b.jsonl "$OPD data/train/opd_mix_e4b.kd.pt"
  export_ e4bOPD 0 /dev/shm/mobile4-tf /dev/shm/ltunpack/google4 "--group 6" 1; }
  train e4bRC2 0 /dev/shm/mobile4-tf runs/sft/e4bRC/epoch0/qat_lora.safetensors data/train/dense_mix_RC2.jsonl "--epochs 1 --lr 3e-5"
  export_ e4bRC2 0 /dev/shm/mobile4-tf /dev/shm/ltunpack/google4 "--group 6" 0 ) & PB1=$!
( [ -f runs/mobile/e2bOPD_fused.tflite ] || { train e2bOPD 1 unsloth/gemma-4-E2B-it-qat-mobile runs/sft/e2bRC/epoch0/qat_lora.safetensors data/train/opd_mix_e2b.jsonl "$OPD data/train/opd_mix_e2b.kd.pt"
  export_ e2bOPD 1 unsloth/gemma-4-E2B-it-qat-mobile /dev/shm/ltunpack/google "" 1; }
  train e2bRC2 1 unsloth/gemma-4-E2B-it-qat-mobile runs/sft/e2bRC/epoch0/qat_lora.safetensors data/train/dense_mix_RC2.jsonl "--epochs 1 --lr 3e-5"
  export_ e2bRC2 1 unsloth/gemma-4-E2B-it-qat-mobile /dev/shm/ltunpack/google "" 0 ) & PB2=$!
wait $PB1 $PB2
judge_start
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
( laneB e4b OPD /dev/shm/e4bfin.dir 9396 43 4.1; laneB e4b RC2 /dev/shm/e4bfin.dir 9396 43 4.1 ) & PB1=$!
( laneB e2b OPD /dev/shm/e2bfin.dir 9397 34.6 7.0; laneB e2b RC2 /dev/shm/e2bfin.dir 9397 34.6 7.0 ) & PB2=$!
wait $PB1 $PB2
log "NIGHT R3 DONE"
