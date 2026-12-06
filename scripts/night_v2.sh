#!/usr/bin/env bash
# Night 2026-10-13 v2 (reports/night_plan_v2_2026-10-13.md + the two independent reviews).
# A. judge up: guided Haiku reading traces (cap 8) -> judge_prose_tx -> reading rows in deployment shape;
#    dense-list / overview targets -> judge filter -> mix C (conversion + MS reading v1 + replay) and
#    mix RC (conversion + overview1000 + guided MS reading x2 + reading-only replay)
# B. Phase 0 done -> judge off -> train 4 (GPU0: E4B C, RC; GPU1: E2B C, RC) -> export 4
# C. judge on: v1 at cap 8 (prompt-only test), conversion-only on frozen journals, MS-dev end-to-end for the 4 tags,
#    paired bootstrap vs v1, q12 reading regression for the selected arm per model
set -uo pipefail
cd /home/luigi/meeting-summarizer; R=reports/night_v2.txt; PY=~/.venvs/vllm/bin/python
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub PATH=$HOME/.venvs/litertlm/bin:$PATH
J="--judge-url http://127.0.0.1:8700/v1 --judge-model judge"
DEPLOY4K="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096"
TX=data/moneyshow/transcripts; REC="--rec runs/v2/ms-gold-rec-dev"; GOLD=runs/v2/ms-gold-dev
log() { echo "$(date +%H:%M) $*" | tee -a $R; }
judge_up() { until curl -sf localhost:8700/v1/models >/dev/null; do sleep 15; done; }
judge_start() { nohup ~/.venvs/cu13/bin/python -m vllm.entrypoints.openai.api_server --model bahadirakdemir/gemma-4-31B-it-text-fp8 \
  --served-model-name judge --tensor-parallel-size 2 --max-model-len 24000 --gpu-memory-utilization 0.85 --max-num-seqs 8 --port 8700 \
  > logs/judge_night.log 2>&1 & judge_up; }
quota_stop() { :; }   # the quota is read by the assistant, not here

# ---------- A ----------
until [ $(ls runs/teacher/haiku-v5c8-ms-train | wc -l) -ge 53 ]; do sleep 60; done
log "guided reading traces: $(ls runs/teacher/haiku-v5c8-ms-train | wc -l); notes/h $(python3 -c "
import json,glob;rs=[json.load(open(f)) for f in glob.glob('runs/teacher/haiku-v5c8-ms-train/*.json')]
print(round(sum(len(r['notes']) for r in rs)/sum(r['timing']['meeting_s'] for r in rs)*3600))")"
mkdir -p runs/teacher/notes-haiku-v5c8-ms-train
python3 - <<'P'
import glob, json, os
for f in glob.glob('runs/teacher/haiku-v5c8-ms-train/*.json'):
    r = json.load(open(f))
    json.dump({'notes': r['notes'], 'prose': ''.join(n['text'].rstrip('。') + f" [{n['ts']}]。" for n in r['notes'])},
              open('runs/teacher/notes-haiku-v5c8-ms-train/' + os.path.basename(f), 'w'), ensure_ascii=False)
P
judge_up
python3 eval/judge_prose_tx.py --candidate runs/teacher/notes-haiku-v5c8-ms-train --split logs/split_ms_train_as_heldout.json \
  --transcripts $TX $J --parallel 16 --out reports/judge_prose_tx_notes-haiku-v5c8-ms-train.json 2>&1 | tail -1 | tee -a $R
$PY distill/build_agent_sft.py --teacher runs/teacher/haiku-v5c8-ms-train --system v5 --notes-per-window 8 --base google/gemma-4-E4B-it \
  --transcripts $TX --judged reports/judge_prose_tx_notes-haiku-v5c8-ms-train.json --reject contradicted,unsupported \
  --window-tokens 1500 --max-tokens 4096 --restart-journal-tokens 1200 --out data/train/agent_sft_rows_ms_c8.jsonl 2>&1 | grep -v -i warn | tail -1 | tee -a $R
until grep -q "HAIKU DONE" logs/haiku_gen.log; do sleep 60; done
T="--targets runs/convert/haiku-rt-q38-v5-ms-train runs/convert/haiku-rt-q38-v5 runs/convert/haiku-onpol-ft-ep0 runs/convert/haiku-onp-e4bv8s"
python3 distill/build_dense_sft.py $T --out data/train/dense_conv_rows.jsonl $J --parallel 16 \
  --mix data/train/dense_mix_C.jsonl > logs/build_dense_C.log 2>&1; tail -3 logs/build_dense_C.log | tee -a $R
python3 distill/build_dense_sft.py $T --out data/train/dense_conv_rows_rc.jsonl $J --parallel 16 --extra-overviews overview1000 \
  --ov-unsupported 0 --ms-reading data/train/agent_sft_rows_ms_c8.jsonl --ms-reading-weight 2 --replay-reading-only \
  --mix data/train/dense_mix_RC.jsonl > logs/build_dense_RC.log 2>&1; tail -3 logs/build_dense_RC.log | tee -a $R

# ---------- B ----------
until grep -q "P0 DENSE DONE\|serve failed" reports/p0_dense.txt; do sleep 120; done
rec() { grep -h "^reports/judge_prose_$1.json" logs/$1.res 2>/dev/null | sed 's/.*recall \([0-9.]*\).*/\1/'; }
for M in e4b e2b; do log "phase0 $M: app $(rec p0-$M-msdev-app) dense500 $(rec p0-$M-msdev-dense500) teacher-notes dense500 $(rec p0-$M-msdevT-dense500)"; done
pkill -f "[s]erved-model-name judge"; sleep 30
train() { # tag gpu base init-lora rows
  CUDA_VISIBLE_DEVICES=$2 $PY distill/sft_mobile_qat.py --base $3 --init-lora $4 --rows $5 --epochs 1 --lr 5e-5 --accum 16 \
    --weight-fq off --out runs/sft/$1 > logs/sft_$1.log 2>&1 || log "$1 sft failed"
  log "$1 $(grep 'val loss' logs/sft_$1.log | tail -1)"; }
export_() { # tag gpu base unpacked gptq-extra
  local T=$1
  [ -f runs/sft/$T/epoch0/qat_lora.safetensors ] || { log "$T: no lora"; return 1; }
  CUDA_VISIBLE_DEVICES=$2 $PY distill/gptq_mobile.py --base $3 --lora runs/sft/$T/epoch0/qat_lora.safetensors --damp 0.001 $5 \
    --out runs/mobile/gptq-$T > logs/gptq_$T.log 2>&1 || { log "$T gptq failed"; return 1; }
  LITERT_UNPACKED=$4 /dev/shm/ltvenv/bin/python distill/inject_litertlm.py --mobile runs/mobile/gptq-$T --activation-type fp32 \
    --no-prefill-1024 --tflite-out runs/mobile/${T}_main.tflite --out runs/mobile/$T.litertlm > logs/inject_$T.log 2>&1 || { log "$T inject failed"; return 1; }
  /dev/shm/ltvenv/bin/python /dev/shm/litertlm-fork/contrib/mobile_fused_attention/python/rewrite_mobile_attention.py \
    runs/mobile/${T}_main.tflite runs/mobile/${T}_fused.tflite > logs/fuse_$T.log 2>&1 || { log "$T fuse failed"; return 1; }
  rm -f runs/mobile/${T}_main.tflite runs/mobile/$T.litertlm; rm -rf runs/mobile/$T.litertlm.dir; log "$T exported"; }
mkdir -p runs/mobile
E4B="/dev/shm/mobile4-tf runs/sft/mobile4/lora-v1s1/epoch0/qat_lora.safetensors"; E2B="unsloth/gemma-4-E2B-it-qat-mobile runs/sft/mobile/lora-kd11/epoch0/qat_lora.safetensors"
( train e4bC 0 $E4B data/train/dense_mix_C.jsonl; train e4bRC 0 $E4B data/train/dense_mix_RC.jsonl
  export_ e4bC 0 /dev/shm/mobile4-tf /dev/shm/ltunpack/google4 "--group 6"; export_ e4bRC 0 /dev/shm/mobile4-tf /dev/shm/ltunpack/google4 "--group 6" ) &
( train e2bC 1 $E2B data/train/dense_mix_C.jsonl; train e2bRC 1 $E2B data/train/dense_mix_RC.jsonl
  export_ e2bC 1 unsloth/gemma-4-E2B-it-qat-mobile /dev/shm/ltunpack/google ""; export_ e2bRC 1 unsloth/gemma-4-E2B-it-qat-mobile /dev/shm/ltunpack/google "" ) &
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
# prompt-only test: v1 at cap 8 (both models in parallel, 32 cores)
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
