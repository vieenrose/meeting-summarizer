#!/bin/bash
# 2026-10-30 round 3: on-policy from e2bP3, lam 0.6 (more length pressure), 240 chunks seed 3; eval budget 0 and 0.75.
# 2026-10-30 round 2: on-policy pairs from e2bP2 only (no teacher), lam 1.0, k 6; DPO e2bP3 from e2bP2.
# 2026-10-29 edit-plan DPO (round after e2bP1): e2bP1 plans alone are 0.92-0.95x, the code budget then cut facts.
# Pairs score length saved minus 1.5x item loss (distill/edit_plan_dpo_pairs.py); DPO e2bP2 from e2bP1, GPU0 only.
# (was: edit-plan SFT, deep research direction 3): student emits per-item K/D/S/M plans (Haiku-teacher, judge-filtered),
# code applies them and enforces a char budget. Student e2bP1 from e2bL1, GPU0 only (GPU1 reserved).
set -uo pipefail
cd /home/luigi/meeting-summarizer; R=reports/compress_dpo.txt; PY=~/.venvs/vllm/bin/python
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub CUDA_VISIBLE_DEVICES=0
J="--judge-url haiku --judge-model haiku"
DOMS=("msdev data/split_msdev.json data/moneyshow/transcripts runs/v2/ms-gold-dev"
      "q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000"
      "ali20 data/split_ali20.json data/alimeeting/transcripts runs/v2/ali-gold")
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
T=e2bP4
python3 distill/edit_plan_dpo_pairs.py --url http://127.0.0.1:8619/v1 --k 6 --n-chunks 240 --parallel 4 --no-teacher --lam 0.6 --seed 3 \
  --samples data/train/edit_plan_dpo4_samples.jsonl --out data/train/edit_plan_dpo4.jsonl > logs/edit_plan_dpo4.log 2>&1 || { log "pairs failed"; exit 1; }
log "plan dpo $(tail -n 1 logs/edit_plan_dpo4.log)"
until [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 3000 ]; do sleep 120; done   # GPU0 shared with LFM3 work
$PY distill/sft_mobile_qat.py --base unsloth/gemma-4-E2B-it-qat-mobile --init-lora $(ls -d runs/sft/e2bP3/epoch*/qat_lora.safetensors | tail -1) \
  --rows data/train/edit_plan_dpo4.jsonl --dpo --beta 0.2 --nll 1.0 --label-smooth 0.1 --lr 1e-5 --epochs 2 --accum 4 --val-sessions 4 \
  --weight-fq off --out runs/sft/$T > logs/sft_$T.log 2>&1 || { log "dpo failed"; exit 1; }
log "$T $(grep -i 'val' logs/sft_$T.log | tail -2 | tr '\n' ' ')"
L=$(ls -d runs/sft/$T/epoch*/qat_lora.safetensors | tail -1)
$PY distill/gptq_mobile.py --base unsloth/gemma-4-E2B-it-qat-mobile --lora $L --damp 0.001 --out runs/mobile/gptq-$T > logs/gptq_$T.log 2>&1 || { log "gptq failed"; exit 1; }
LITERT_UNPACKED=/dev/shm/ltunpack/google /dev/shm/ltvenv/bin/python distill/inject_litertlm.py --litert-lm $HOME/.venvs/litertlm/bin/litert-lm --mobile runs/mobile/gptq-$T --activation-type fp32 \
  --no-prefill-1024 --tflite-out runs/mobile/${T}_main.tflite --out runs/mobile/$T.litertlm > logs/inject_$T.log 2>&1 || { log "inject failed"; exit 1; }
/dev/shm/ltvenv/bin/python /dev/shm/litertlm-fork/contrib/mobile_fused_attention/python/rewrite_mobile_attention.py \
  runs/mobile/${T}_main.tflite runs/mobile/${T}_fused.tflite > logs/fuse_$T.log 2>&1 || { log "fuse failed"; exit 1; }
rm -f runs/mobile/${T}_main.tflite runs/mobile/$T.litertlm; rm -rf runs/mobile/$T.litertlm.dir; log "$T exported"
kill $(cat logs/mfa_e2bP3.pid) 2>/dev/null; sleep 5
nohup python3 eval/mfa_server.py --dir /dev/shm/e2bfin.dir --main runs/mobile/${T}_fused.tflite --fused --weight-cache runs/mobile/rep-$T.wcache \
  --ctx 4096 --workers 4 --threads 8 --port 8619 > logs/mfa_$T.log 2>&1 &
echo $! > logs/mfa_$T.pid
until curl -s localhost:8619/v1/models > /dev/null; do sleep 20; done; log "$T server up :8619"
ev() { local D=$1 SP=$2 G=$4 b=$5 t=ep-$1-$T-b$5
  python3 eval/edit_plan.py --src runs/student/s5-$D-e2bOPD --out runs/student/$t --url http://127.0.0.1:8619/v1 --ratio 0.6 --budget $( [ $b = 0 ] && echo 0 || echo 0.$b ) >> logs/editplan_$t.log 2>&1
  python3 eval/code_pass.py --src runs/student/$t --out runs/student/$t-cp | tee -a $R
  python3 eval/judge_prose.py --units --candidate runs/student/$t-cp $J --parallel 8 --split $SP --gold $G --out reports/judge_prose_haiku_$t-cp.json 2>&1 | tail -1 | tee -a $R
  python3 eval/judge_retention.py --orig runs/student/s5-$D-e2bOPD --short runs/student/$t-cp $J --verify-url sonnet --parallel 8 --out reports/retention_hv_$t-cp.json 2>&1 | tail -1 | tee -a $R; }
for S in "${DOMS[@]}"; do read D SP TR G <<< "$S"; ev $D $SP $TR $G 0; ev $D $SP $TR $G 75; done
python3 - <<'PY' | tee -a $R
import json, glob
for t in sorted(glob.glob("runs/student/ep-*-e2bP4-b*")):
    if t.endswith("-cp"): continue
    a = b = 0
    for f in glob.glob(t + "/*.json"):
        d = json.load(open(f)); a += d.get("chars_in", 0); b += d.get("chars_out", 0)
    print(t, f"ratio {b / max(a, 1):.2f}")
PY
log "PLAN DPO4 DONE"
