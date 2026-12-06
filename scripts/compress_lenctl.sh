#!/bin/bash
# 2026-10-29 length-conditioned SFT (deep research direction 2): Haiku compresses the training chunks at budgets 0.45 / 0.6,
# Haiku ignores the budget (median 0.79-0.82), so v2 keeps any faithful reply <= 0.9x: the hindsight length label makes it valid;
# each row's prompt states the reply's real length (hindsight label), student e2bL1 from e2bC5, GPU0 only (GPU1 reserved).
set -uo pipefail
cd /home/luigi/meeting-summarizer; R=reports/compress_dpo.txt; PY=~/.venvs/vllm/bin/python
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub CUDA_VISIBLE_DEVICES=0
J="--judge-url haiku --judge-model haiku"
DOMS=("msdev data/split_msdev.json data/moneyshow/transcripts runs/v2/ms-gold-dev"
      "q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000"
      "ali20 data/split_ali20.json data/alimeeting/transcripts runs/v2/ali-gold")
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
T=e2bL1
while pgrep -f "compress_teacher.py" > /dev/null; do sleep 60; done   # v2: teacher already running from v1
python3 - <<'PY' | tee -a $R
import json, random, sys
sys.path.insert(0, "eval"); from compress_pass import TARGET
random.seed(0); rows, n = [], {}
for f in ["compress_teacher", "compress_teacher_b45", "compress_teacher_b60"]:
    k = [json.loads(l) for l in open(f"data/train/{f}.jsonl")]; k = [r for r in k if r["anchors_ok"] and "distorted" not in r["verdicts"] and r["verdicts"].count("lost") <= 0.15 * r["n_in"] and r["chars_out"] <= 0.9 * r["chars_in"]]; n[f] = len(k)
    for r in k:
        u, a = r["messages"]
        rows.append({"session": r["id"], "messages": [{"role": "user", "content": u["content"] + TARGET.format(c=round(r["chars_out"], -1))}, a], "loss_turns": [1]})
nc = len(rows)
rep = [json.loads(l) for l in open("data/train/dense_mix_RC2.jsonl")]
rows += random.sample(rep, min(len(rep), nc // 2)); random.shuffle(rows)
with open("data/train/compress_lenctl.jsonl", "w") as f:
    f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
print(f"lenctl rows: {n} kept, {nc} compression + {len(rows) - nc} replay")
PY
$PY distill/sft_mobile_qat.py --base unsloth/gemma-4-E2B-it-qat-mobile --init-lora $(ls -d runs/sft/e2bC5/epoch*/qat_lora.safetensors | tail -1) \
  --rows data/train/compress_lenctl.jsonl --accum 16 --weight-fq off --epochs 2 --lr 5e-5 --val-sessions 4 --out runs/sft/$T > logs/sft_$T.log 2>&1 || { log "sft failed"; exit 1; }
log "$T $(grep 'val loss' logs/sft_$T.log | tail -2 | tr '\n' ' ')"
L=$(ls -d runs/sft/$T/epoch*/qat_lora.safetensors | tail -1)
$PY distill/gptq_mobile.py --base unsloth/gemma-4-E2B-it-qat-mobile --lora $L --damp 0.001 --out runs/mobile/gptq-$T > logs/gptq_$T.log 2>&1 || { log "gptq failed"; exit 1; }
LITERT_UNPACKED=/dev/shm/ltunpack/google /dev/shm/ltvenv/bin/python distill/inject_litertlm.py --litert-lm $HOME/.venvs/litertlm/bin/litert-lm --mobile runs/mobile/gptq-$T --activation-type fp32 \
  --no-prefill-1024 --tflite-out runs/mobile/${T}_main.tflite --out runs/mobile/$T.litertlm > logs/inject_$T.log 2>&1 || { log "inject failed"; exit 1; }
/dev/shm/ltvenv/bin/python /dev/shm/litertlm-fork/contrib/mobile_fused_attention/python/rewrite_mobile_attention.py \
  runs/mobile/${T}_main.tflite runs/mobile/${T}_fused.tflite > logs/fuse_$T.log 2>&1 || { log "fuse failed"; exit 1; }
rm -f runs/mobile/${T}_main.tflite runs/mobile/$T.litertlm; rm -rf runs/mobile/$T.litertlm.dir; log "$T exported"
until grep -q "DPO R4 DONE" $R; do sleep 120; done
kill $(cat logs/mfa_e2bC5.pid) 2>/dev/null; sleep 5
nohup python3 eval/mfa_server.py --dir /dev/shm/e2bfin.dir --main runs/mobile/${T}_fused.tflite --fused --weight-cache runs/mobile/rep-$T.wcache \
  --ctx 4096 --workers 4 --threads 8 --port 8619 > logs/mfa_$T.log 2>&1 &
echo $! > logs/mfa_$T.pid
until curl -s localhost:8619/v1/models > /dev/null; do sleep 20; done; log "$T server up :8619"
ev() { local D=$1 SP=$2 TR=$3 G=$4 r=$5 t=c2-$1-$T-t$5
  COMPRESS_STYLE=grouped COMPRESS_TARGET=0.$r python3 eval/compress_pass.py --src runs/student/s5-$D-e2bOPD --out runs/student/$t --url http://127.0.0.1:8619/v1 \
    --ratio 0.75 --chunk-chars 1600 --max-tokens 2200 --parallel 4 >> logs/compress_$t.log 2>&1
  python3 eval/code_pass.py --src runs/student/$t --out runs/student/$t-cp | tee -a $R
  python3 eval/judge_prose.py --units --candidate runs/student/$t-cp $J --parallel 8 --split $SP --gold $G --out reports/judge_prose_haiku_$t-cp.json 2>&1 | tail -1 | tee -a $R
  python3 eval/judge_retention.py --orig runs/student/s5-$D-e2bOPD --short runs/student/$t $J --verify-url sonnet --parallel 8 --out reports/retention_hv_$t.json 2>&1 | tail -1 | tee -a $R; }
for S in "${DOMS[@]}"; do read D SP TR G <<< "$S"; ev $D $SP $TR $G 65; done
read D SP TR G <<< "${DOMS[0]}"; ev $D $SP $TR $G 5
python3 - <<'PY' | tee -a $R
import json, glob
for t in sorted(glob.glob("runs/student/c2-*-e2bL1-t*")) + sorted(glob.glob("runs/student/c2-*-e2bC5")):
    a = b = 0
    for f in glob.glob(t + "/*.json"):
        d = json.load(open(f)); a += d.get("chars_in", 0); b += d.get("chars_out", 0)
    if a: print(f"{t}: chars_out/chars_in {b / a:.2f}")
PY
log "LENCTL DONE"
