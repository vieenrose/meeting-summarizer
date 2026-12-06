#!/usr/bin/env bash
# OPD round 2 (2026-10-16), after review (reports/opd2_plan.md): re-roll the round-1 sessions with the OPD1 student too
# (after each model's fresh-session lane in scripts/opd2_rollouts.sh), teacher-score round-2 rollouts only (round-1 KD
# rows are RC-policy states: dropped), mix + 240 replay rows (new seed), wait for the RC2 eval (night_r3) to finish,
# judge off, train e?bOPD2 from e?bOPD/epoch1 for 1 epoch (data doubled), export, judge on, 3-domain eval vs OPD1.
set -uo pipefail
cd /home/luigi/meeting-summarizer; R=reports/opd2.txt; PY=~/.venvs/vllm/bin/python
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
J="--judge-url http://127.0.0.1:8700/v1 --judge-model judge"; REC="--rec runs/v2/ms-gold-rec-dev"
S5="--list-cap 30 --list-frac 1.0 --no-overview"
DEPLOY4K="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096"
log() { echo "$(date +%H:%M) $*" | tee -a $R; }
judge_up() { until curl -sf localhost:8700/v1/models >/dev/null; do sleep 15; done; }
judge_start() { nohup ~/.venvs/cu13/bin/python -m vllm.entrypoints.openai.api_server --model bahadirakdemir/gemma-4-31B-it-text-fp8 \
  --served-model-name judge --tensor-parallel-size 2 --max-model-len 24000 --gpu-memory-utilization 0.85 --max-num-seqs 8 --port 8700 \
  > logs/judge_opd2.log 2>&1 & judge_up; }

# 1. re-roll the round-1 sessions with the OPD1 students
reroll() { # tag dir port pp tg threads
  local T=$1 DIR=$2 PORT=$3 PP=$4 TG=$5 TH=$6
  until grep -q "ROLLOUT DONE $T" logs/opd2_rollouts.log; do sleep 120; done
  python3 eval/mfa_server.py --dir $DIR --main runs/mobile/${T}_fused.tflite --fused --weight-cache runs/mobile/$T.wcache \
    --ctx 4096 --workers 3 --threads $TH --port $PORT --log-prefix logs/mfa_opd2r$T > logs/mfa_server_opd2r$T.log 2>&1 & local SP=$!
  until grep -qE "ready|failed" logs/mfa_server_opd2r$T.log; do sleep 3; done
  grep -q failed logs/mfa_server_opd2r$T.log && { log "$T reroll serve failed"; return 1; }
  for d in "ms data/moneyshow/transcripts" "ali data/alimeeting/transcripts" "ivod data/v2/transcripts"; do read D TR <<< "$d"
    python3 eval/realtime_agent.py --url http://127.0.0.1:$PORT/v1 --model "$T,cpu,4096" --parallel 3 --split data/split_opd_$D.json \
      --transcripts $TR --phone-pp $PP --phone-tg $TG --out runs/student/opd2r-$D-$T $DEPLOY4K --notes-per-window 8 --dump-prompts 2>&1 | grep -vi warn | tail -1 | tee -a $R
  done
  kill $SP; wait $SP 2>/dev/null; log "REROLL DONE $T"; }
reroll e2bOPD /dev/shm/e2bfin.dir 9432 34.6 7.0 6 &
P1=$!
reroll e4bOPD /dev/shm/e4bfin.dir 9433 43 4.1 6 &
P2=$!
wait $P1; wait $P2

# 2. teacher scoring (judge must be up), clean, mix
judge_up
mkdir -p data/train/opd2
for V in e2b e4b; do T=${V}OPD
  for D in ms ali ivod; do for K in opd2 opd2r; do
    $PY distill/opd_teacher.py --traces runs/student/$K-$D-$T --out-rows data/train/opd2/$K-$D-$T.rows.jsonl \
      --out-kd data/train/opd2/$K-$D-$T.kd.pt > logs/opd2_teacher_$K-$D-$T.log 2>&1 || log "$K-$D-$T teacher failed"
  done; done
  $PY distill/opd_clean.py data/train/opd2/opd2{,r}-{ms,ali,ivod}-$T.kd.pt 2>&1 | grep -v -i warn | tee -a $R
  $PY distill/opd_mix.py --kd data/train/opd2/opd2{,r}-{ms,ali,ivod}-$T.clean.kd.pt --replay data/train/dense_conv_rows_rc.jsonl \
    --replay-n 240 --seed 2 --out data/train/opd2_mix_$V 2>&1 | grep -v -i warn | tee -a $R
done

# 3. wait for the RC2 eval, judge off, train + export
until grep -q "NIGHT R3 DONE" reports/night_r3.txt; do sleep 300; done
JP=$(pgrep -f "[s]erved-model-name judge" | head -1); [ -n "$JP" ] && kill $JP
gpu_free() { [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>3000' | wc -l) = 0 ]; }
for i in $(seq 60); do gpu_free && break; sleep 10; done
if ! gpu_free; then
  for q in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do grep -qa "vllm\|EngineCore" /proc/$q/cmdline 2>/dev/null && kill $q; done
  for i in $(seq 30); do gpu_free && break; sleep 10; done
fi
gpu_free || { log "GPUs still busy: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"; judge_start; log "OPD2 DONE"; exit 1; }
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
OPD="--epochs 1 --lr 5e-5 --val-sessions 1 --kd-weight 1.0 --kd"
( train e4bOPD2 0 /dev/shm/mobile4-tf runs/sft/e4bOPD/epoch1/qat_lora.safetensors data/train/opd2_mix_e4b.jsonl "$OPD data/train/opd2_mix_e4b.kd.pt"
  export_ e4bOPD2 0 /dev/shm/mobile4-tf /dev/shm/ltunpack/google4 "--group 6" 0 ) & PB1=$!
( train e2bOPD2 1 unsloth/gemma-4-E2B-it-qat-mobile runs/sft/e2bOPD/epoch1/qat_lora.safetensors data/train/opd2_mix_e2b.jsonl "$OPD data/train/opd2_mix_e2b.kd.pt"
  export_ e2bOPD2 1 unsloth/gemma-4-E2B-it-qat-mobile /dev/shm/ltunpack/google "" 0 ) & PB2=$!
wait $PB1; wait $PB2
judge_start; log "judge back up"

# 4. 3-domain eval vs OPD1 (same lane as scripts/opd_eval.sh)
serve() { nohup python3 eval/mfa_server.py --dir $2 --main $3 --fused --weight-cache $4 --ctx 4096 --workers 3 --threads 8 --port $5 \
    --log-prefix logs/mfa_$1 > logs/mfa_server_$1.log 2>&1 & echo $!
  until grep -qE "ready|failed" logs/mfa_server_$1.log; do sleep 3; done; }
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
  python3 distill/convert_targets.py --journals $Jr --only $SP --urls http://127.0.0.1:$PORT/v1 --model x --parallel 3 \
    --max-journal-chars 3900 --segment-min 20 --dense-list 500 $S5 --out runs/convert/$t > logs/$t.log 2>&1 || log "$t convert rc=$?"
  score $t $Jr $SP $G "$GF" $PP $TG
  python3 eval/judge_prose_tx.py --candidate runs/student/$t $J --split $SP --transcripts $TR --out reports/judge_prose_tx_$t.json 2>&1 | tail -1 | tee -a $R
  [ -f reports/judge_prose_$B.json ] && python3 eval/paired_bootstrap.py --a reports/judge_prose_$B.json --b reports/judge_prose_$t.json \
    $([ $PFX = msdev ] && echo $REC) | tee -a $R; }
laneB() { # V arm dir port pp tg
  local V=$1 T=$1$2 DIR=$3 PORT=$4 PP=$5 TG=$6
  [ -f runs/mobile/${T}_fused.tflite ] || { log "$T: no engine"; return; }
  for S in "$MS" "$Q12" "$ALI"; do read PFX SP TR G GF <<< "$S"
    log "== $T $PFX reading"
    env PREFIX=$PFX SPLIT=$SP TR=$TR PP=$PP TG=$TG bash scripts/mfa_quick.sh $T $DIR runs/mobile/${T}_fused.tflite runs/mobile/$T.wcache 4096 3 $PORT "$DEPLOY4K --notes-per-window 8" | tail -1 | tee -a $R
    python3 eval/judge_prose_tx.py --candidate runs/student/$PFX-$T $J --split $SP --transcripts $TR --out reports/judge_prose_tx_$PFX-$T.json 2>&1 | tail -1 | tee -a $R
    local p=$(serve $T $DIR runs/mobile/${T}_fused.tflite runs/mobile/$T.wcache $PORT); grep -q failed logs/mfa_server_$T.log && { log "$T serve failed"; return; }
    s5 s5-$PFX-$T runs/student/$PFX-$T $PORT $S $PP $TG s5-$PFX-${V}OPD
    kill $p; wait $p 2>/dev/null
  done
  log "LANE DONE $T"; }
laneB e2b OPD2 /dev/shm/e2bfin.dir 9440 34.6 7.0 &
P3=$!
laneB e4b OPD2 /dev/shm/e4bfin.dir 9441 43 4.1 &
P4=$!
wait $P3; wait $P4
for V in e2b e4b; do
  $PY eval/paired_gate.py --pairs $(for p in msdev q12 ali20; do echo -n "reports/judge_prose_tx_$p-${V}OPD.json:reports/judge_prose_tx_$p-${V}OPD2.json "; done) 2>&1 | tail -9 | sed "s/^/$V /" | tee -a $R
done
log "OPD2 DONE"
