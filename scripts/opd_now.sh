#!/usr/bin/env bash
# Round 3 OPD, pulled forward into the idle GPU window of 2026-10-15 morning: judge off -> train + export e4bOPD (GPU 0)
# and e2bOPD (GPU 1) -> judge back on. night_r3.sh then skips these arms (engine already on disk).
set -uo pipefail
cd /home/luigi/meeting-summarizer; R=reports/opd_now.txt; PY=~/.venvs/vllm/bin/python
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
J="--judge-url http://127.0.0.1:8700/v1 --judge-model judge"; REC="--rec runs/v2/ms-gold-rec-dev"
S5="--list-cap 30 --list-frac 1.0 --no-overview"
DEPLOY4K="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096"
log() { echo "$(date +%H:%M) $*" | tee -a $R; }
judge_up() { until curl -sf localhost:8700/v1/models >/dev/null; do sleep 15; done; }
judge_start() { nohup ~/.venvs/cu13/bin/python -m vllm.entrypoints.openai.api_server --model bahadirakdemir/gemma-4-31B-it-text-fp8 \
  --served-model-name judge --tensor-parallel-size 2 --max-model-len 24000 --gpu-memory-utilization 0.85 --max-num-seqs 8 --port 8700 \
  > logs/judge_opd_now.log 2>&1 & judge_up; }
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

JP=$(pgrep -f "[s]erved-model-name judge" | head -1); [ -n "$JP" ] && kill $JP
gpu_free() { [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>3000' | wc -l) = 0 ]; }
for i in $(seq 60); do gpu_free && break; sleep 10; done
if ! gpu_free; then   # vLLM TP2 EngineCore children can outlive the API server: kill only vllm processes holding GPU memory
  for q in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do grep -qa "vllm\|EngineCore" /proc/$q/cmdline 2>/dev/null && kill $q; done
  for i in $(seq 30); do gpu_free && break; sleep 10; done
fi
gpu_free || { log "GPUs still busy after judge stop: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' '); OPD NOW DONE"; judge_start; exit 1; }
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
( train e4bOPD 0 /dev/shm/mobile4-tf runs/sft/e4bRC/epoch0/qat_lora.safetensors data/train/opd_mix_e4b.jsonl "$OPD data/train/opd_mix_e4b.kd.pt"
  export_ e4bOPD 0 /dev/shm/mobile4-tf /dev/shm/ltunpack/google4 "--group 6" 1 ) & PB1=$!
( train e2bOPD 1 unsloth/gemma-4-E2B-it-qat-mobile runs/sft/e2bRC/epoch0/qat_lora.safetensors data/train/opd_mix_e2b.jsonl "$OPD data/train/opd_mix_e2b.kd.pt"
  export_ e2bOPD 1 unsloth/gemma-4-E2B-it-qat-mobile /dev/shm/ltunpack/google "" 1 ) & PB2=$!
wait $PB1 $PB2
judge_start; log "judge back up"
log "OPD NOW DONE"
