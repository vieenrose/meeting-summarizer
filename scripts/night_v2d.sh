#!/usr/bin/env bash
# Repair of night_v2.sh: the two build_dense_sft calls ran under system python3 (no `requests`) so mixes C/RC were
# never written and the 4 SFT arms failed. This script: builds the mixes with the venv python (judge up), waits for
# night_v2.sh to finish its v1 cap-8 prompt-only test, stops it before its (empty) run_model loop, then runs B + C.
set -uo pipefail
cd /home/luigi/meeting-summarizer; R=reports/night_v2.txt; PY=~/.venvs/vllm/bin/python
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
J="--judge-url http://127.0.0.1:8700/v1 --judge-model judge"
DEPLOY4K="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096"
TX=data/moneyshow/transcripts; REC="--rec runs/v2/ms-gold-rec-dev"; GOLD=runs/v2/ms-gold-dev
log() { echo "$(date +%H:%M) $*" | tee -a $R; }
judge_up() { until curl -sf localhost:8700/v1/models >/dev/null; do sleep 15; done; }
judge_start() { nohup ~/.venvs/cu13/bin/python -m vllm.entrypoints.openai.api_server --model bahadirakdemir/gemma-4-31B-it-text-fp8 \
  --served-model-name judge --tensor-parallel-size 2 --max-model-len 24000 --gpu-memory-utilization 0.85 --max-num-seqs 8 --port 8700 \
  > logs/judge_night.log 2>&1 & judge_up; }
# night_v2d: night_v2b's export step needed ~/.venvs/litertlm/bin on PATH for `litert-lm pack` (inject failed for e2bC);
# PATH is now set on the inject command only. Waits for the running e4bRC SFT and e2bRC GPTQ, exports the 4 arms, then section C.
while pgrep -f "[s]ft_mobile_qat.py|[g]ptq_mobile.py" >/dev/null; do sleep 60; done
log "SFT/GPTQ processes finished; exporting"
export_() { # tag gpu base unpacked gptq-extra
  local T=$1
  [ -f runs/sft/$T/epoch0/qat_lora.safetensors ] || { log "$T: no lora"; return 1; }
  if ! [ -f runs/mobile/${T}_main.tflite ]; then
    grep -q "val loss" logs/gptq_$T.log 2>/dev/null && [ -d runs/mobile/gptq-$T ] || \
    CUDA_VISIBLE_DEVICES=$2 $PY distill/gptq_mobile.py --base $3 --lora runs/sft/$T/epoch0/qat_lora.safetensors --damp 0.001 $5 \
      --out runs/mobile/gptq-$T > logs/gptq_$T.log 2>&1 || { log "$T gptq failed"; return 1; }
    PATH=$HOME/.venvs/litertlm/bin:$PATH LITERT_UNPACKED=$4 /dev/shm/ltvenv/bin/python distill/inject_litertlm.py --mobile runs/mobile/gptq-$T --activation-type fp32 \
      --no-prefill-1024 --tflite-out runs/mobile/${T}_main.tflite --out runs/mobile/$T.litertlm > logs/inject_$T.log 2>&1 || { log "$T inject failed"; return 1; }
  fi
  /dev/shm/ltvenv/bin/python /dev/shm/litertlm-fork/contrib/mobile_fused_attention/python/rewrite_mobile_attention.py \
    runs/mobile/${T}_main.tflite runs/mobile/${T}_fused.tflite > logs/fuse_$T.log 2>&1 || { log "$T fuse failed"; return 1; }
  rm -f runs/mobile/${T}_main.tflite runs/mobile/$T.litertlm; rm -rf runs/mobile/$T.litertlm.dir; log "$T exported ($(grep 'GPTQ val loss' logs/gptq_$T.log | tail -1))"; }
( export_ e4bC 0 /dev/shm/mobile4-tf /dev/shm/ltunpack/google4 "--group 6"; export_ e4bRC 0 /dev/shm/mobile4-tf /dev/shm/ltunpack/google4 "--group 6" ) &
( export_ e2bC 1 unsloth/gemma-4-E2B-it-qat-mobile /dev/shm/ltunpack/google ""; export_ e2bRC 1 unsloth/gemma-4-E2B-it-qat-mobile /dev/shm/ltunpack/google "" ) &
wait
judge_start

# ---------- C ----------
serve() { # tag dir main wcache port -> prints pid
  nohup python3 eval/mfa_server.py --dir $2 --main $3 --fused --weight-cache $4 --ctx 4096 --workers 3 --threads 8 --port $5 \
    --log-prefix logs/mfa_$1 > logs/mfa_server_$1.log 2>&1 & echo $!
  until grep -qE "ready|failed" logs/mfa_server_$1.log; do sleep 3; done; }
score() { # tag(run name) journals-dir convert-out split gold pp tg
  local t=$1 Jr=$2 o=$3 SP=$4 G=$5
  { python3 eval/prose_dir.py $o $Jr runs/student/$t $t
    python3 eval/judge_prose.py --units --candidate runs/student/$t $J --split $SP --gold $G --out reports/judge_prose_$t.json 2>&1 | tail -1
    python3 eval/summary_metrics.py --report reports/judge_prose_$t.json $([ $G = $GOLD ] && echo $REC || echo --gold $G) --journals $Jr --convert $o --phone-pp $6 --phone-tg $7
    python3 eval/judge_prose_notes.py --dir $o $J --out reports/judge_prose_notes_$t.json 2>&1 | tail -1; } > logs/$t.res 2>&1
  cat logs/$t.res >> $R; }
conv() { # name journals-dir port split gold pp tg
  python3 distill/convert_targets.py --journals $2 --only $4 --urls http://127.0.0.1:$3/v1 --model x --parallel 3 \
    --max-journal-chars 3900 --segment-min 20 --dense-list 500 --out runs/convert/$1 > logs/$1.log 2>&1
  score $1 $2 runs/convert/$1 $4 $5 $6 $7; }
e2e() { # tag dir main wcache port pp tg deploy-extra journals-out-prefix
  local T=$1 DIR=$2 MAIN=$3 WC=$4 PORT=$5 PP=$6 TG=$7 X=$8 PFX=$9
  env PREFIX=$PFX SPLIT=data/split_msdev.json TR=$TX PP=$PP TG=$TG bash scripts/mfa_quick.sh $T $DIR $MAIN $WC 4096 3 $PORT "$DEPLOY4K $X" | tail -1 | tee -a $R
  local p=$(serve $T $DIR $MAIN $WC $PORT); grep -q failed logs/mfa_server_$T.log && { log "$T serve failed"; return; }
  conv nv-$PFX-$T-d500 runs/student/$PFX-$T $PORT data/split_msdev.json $GOLD $PP $TG
  python3 eval/judge_prose_tx.py --candidate runs/student/$PFX-$T $J --split data/split_msdev.json --transcripts $TX \
    --out reports/judge_prose_tx_$PFX-$T.json 2>&1 | tail -1 | tee -a $R
  kill $p; wait $p 2>/dev/null; }
boot() { python3 eval/paired_bootstrap.py --a reports/judge_prose_$1.json --b reports/judge_prose_$2.json $REC | tee -a $R; }
V1E4="/dev/shm/e4bfin.dir /dev/shm/e4b_fused.tflite /dev/shm/mfa/e4bv1.wcache"; V1E2="/dev/shm/e2bfin.dir /dev/shm/e2b_fused.tflite /dev/shm/mfa/e2bv1.wcache"
( log "== e4bv1 cap 8 (prompt only)"; e2e e4bv1c8 ${V1E4} 9392 43 4.1 "--notes-per-window 8" msdev ) &
( log "== e2bv1 cap 8 (prompt only)"; e2e e2bv1c8 ${V1E2} 9393 34.6 7.0 "--notes-per-window 8" msdev ) &
wait
boot p0-e4b-msdev-dense500 nv-msdev-e4bv1c8-d500; boot p0-e2b-msdev-dense500 nv-msdev-e2bv1c8-d500
# new models
run_model() { # V(e4b|e2b) dir port pp tg
  local V=$1 DIR=$2 PORT=$3 PP=$4 TG=$5
  for A in C RC; do T=$V$A; [ -f runs/mobile/${T}_fused.tflite ] || continue
    X=""; [ $A = RC ] && X="--notes-per-window 8"
    log "== $T conversion-only on frozen v1 journals"
    p=$(serve $T $DIR runs/mobile/${T}_fused.tflite runs/mobile/$T.wcache $PORT); grep -q failed logs/mfa_server_$T.log && { log "$T serve failed"; continue; }
    conv nv-conv-$T-d500 runs/student/msdev-${V}v1 $PORT data/split_msdev.json $GOLD $PP $TG; kill $p; wait $p 2>/dev/null
    boot p0-$V-msdev-dense500 nv-conv-$T-d500
    log "== $T MS-dev end to end"
    e2e $T $DIR runs/mobile/${T}_fused.tflite runs/mobile/$T.wcache $PORT $PP $TG "$X" msdev
    boot p0-$V-msdev-dense500 nv-msdev-$T-d500
  done
  # q12 regression for the better arm on MS-dev
  best=$(python3 -c "
import json,sys
def r(t):
  try: j=json.load(open(f'reports/judge_prose_nv-msdev-{t}-d500.json')); return j['coverage']
  except Exception: return -1
print(max(['${V}C','${V}RC'], key=r))")
  X=""; [ $best = ${V}RC ] && X="--notes-per-window 8"
  log "== $best q12 reading regression"
  env PP=$PP TG=$TG bash scripts/mfa_quick.sh $best $DIR runs/mobile/${best}_fused.tflite runs/mobile/$best.wcache 4096 3 $PORT "$DEPLOY4K $X" | tail -1 | tee -a $R
  python3 eval/section_precision.py --candidate runs/student/q12-$best --split data/split_rt_quick12.json --transcripts data/v2/transcripts $J \
    --out reports/section_precision_q12-$best.json 2>&1 | tail -2 | tee -a $R
  python3 eval/judge_prose_tx.py --candidate runs/student/q12-$best $J --split data/split_rt_quick12.json --transcripts data/v2/transcripts \
    --out reports/judge_prose_tx_q12-$best.json 2>&1 | tail -1 | tee -a $R; }
run_model e4b /dev/shm/e4bfin.dir 9392 43 4.1 &
run_model e2b /dev/shm/e2bfin.dir 9393 34.6 7.0 &
wait
log "NIGHT V2 DONE"
