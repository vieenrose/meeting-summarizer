#!/usr/bin/env bash
# 2026-10-27 night: compression phase 1 for E2B (OpenCode Go quota is low -> Haiku low is teacher AND judge).
# 1) Haiku judges re-baseline s5/c0/c1 on all 3 domains (GLM numbers are not comparable to new arms).
# 2) Haiku teacher (grouped style) on E2B ctrain-* lists, refreshed while onpol-ft-ep0 converts.
# 3) 01:00 Taipei (17:00 UTC) or when lists are done: SFT e2bC1 from e2bOPD (compression rows + equal replay), export LiteRT.
# 4) Eval on msdev/q12/ali20: compression of the s5 E2B lists with e2bC1 (c2) + list regression (s5 with e2bC1).
set -uo pipefail
cd /home/luigi/meeting-summarizer; R=reports/compress_night.txt; PY=~/.venvs/vllm/bin/python
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
J="--judge-url haiku --judge-model haiku"
S5="--max-journal-chars 3900 --segment-min 20 --dense-list 500 --list-cap 30 --list-frac 1.0 --no-overview"
DOMS=("msdev data/split_msdev.json data/moneyshow/transcripts runs/v2/ms-gold-dev"
      "q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000"
      "ali20 data/split_ali20.json data/alimeeting/transcripts runs/v2/ali-gold")
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
judge_all() { # tag dom split tx gold [orig for retention]
  local t=$1 SP=$3 TR=$4 G=$5
  [ -f reports/judge_prose_haiku_$t.json ] || python3 eval/judge_prose.py --units --candidate runs/student/$t $J --parallel 8 --split $SP --gold $G \
    --out reports/judge_prose_haiku_$t.json 2>&1 | tail -1 | tee -a $R
  [ -f reports/judge_prose_tx_haiku_$t.json ] || python3 eval/judge_prose_tx.py --candidate runs/student/$t $J --split $SP --transcripts $TR \
    --out reports/judge_prose_tx_haiku_$t.json 2>&1 | tail -1 | tee -a $R
  [ -n "${6:-}" ] && { [ -f reports/retention_haiku_$t.json ] || python3 eval/judge_retention.py --orig runs/student/$6 --short runs/student/$t $J --parallel 8 \
    --out reports/retention_haiku_$t.json 2>&1 | tail -1 | tee -a $R; }; true; }
teacher() { python3 distill/compress_teacher.py --teacher-url haiku --teacher-model h --judge-url haiku --judge-model h --style grouped \
  --parallel 8 --out data/train/compress_teacher.jsonl 2>&1 | tail -1 | tee -a $R; }

log "== night start"; kill 2098684 2>/dev/null   # idle google E4B vLLM on GPU1
( for S in "${DOMS[@]}"; do read D SP TR G <<< "$S"; for A in e2bOPD e4bOPD; do
    judge_all s5-$D-$A $D $SP $TR $G; judge_all c0-$D-$A $D $SP $TR $G s5-$D-$A
    [ -d runs/student/c1-$D-$A ] && judge_all c1-$D-$A $D $SP $TR $G s5-$D-$A; done; done; log "baselines judged" ) &
PJ=$!
# teacher loop: refresh partial onpol lists hourly until conversion finishes or 17:00 UTC
while :; do
  for d in runs/convert/ctrain-*; do b=$(basename $d); j=${b#ctrain-}; python3 eval/prose_dir.py $d runs/student/$j runs/student/$b $b > /dev/null 2>&1; done
  teacher; log "teacher rows kept: $(grep -c '"keep": true' data/train/compress_teacher.jsonl)"
  grep -q "TRAIN LISTS DONE" <(tail -1 logs/compress_train_lists.log 2>/dev/null; grep "TRAIN LISTS DONE" reports/compress_study.txt | tail -1 | grep -v "09:53") && break
  [ $(date -u +%H) -ge 17 ] && break; sleep 1800
done
# SFT rows: kept chunks (user/assistant, loss on the reply) + equal-size replay of the list conversion data
python3 - <<'PY' | tee -a $R
import json, random
random.seed(0)
k = [json.loads(l) for l in open("data/train/compress_teacher.jsonl")]
k = [r for r in k if r["keep"]]
rows = [{"session": r["id"], "messages": r["messages"], "loss_turns": [1]} for r in k]
rep = [json.loads(l) for l in open("data/train/dense_mix_RC2.jsonl")]
rows += random.sample(rep, min(len(rep), max(len(rows), 200)))
random.shuffle(rows)
with open("data/train/compress_sft_e2b.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"sft rows: {len(k)} compression + {len(rows) - len(k)} replay")
PY
CUDA_VISIBLE_DEVICES=1 $PY distill/sft_mobile_qat.py --base unsloth/gemma-4-E2B-it-qat-mobile --init-lora runs/sft/e2bOPD/epoch1/qat_lora.safetensors \
  --rows data/train/compress_sft_e2b.jsonl --accum 16 --weight-fq off --epochs 2 --lr 5e-5 --val-sessions 4 --out runs/sft/e2bC1 > logs/sft_e2bC1.log 2>&1 || log "sft failed"
log "e2bC1 $(grep 'val loss' logs/sft_e2bC1.log | tail -2 | tr '\n' ' ')"
T=e2bC1 L=$(ls -d runs/sft/e2bC1/epoch*/qat_lora.safetensors | tail -1)
CUDA_VISIBLE_DEVICES=1 $PY distill/gptq_mobile.py --base unsloth/gemma-4-E2B-it-qat-mobile --lora $L --damp 0.001 --out runs/mobile/gptq-$T > logs/gptq_$T.log 2>&1 || { log "gptq failed"; exit 1; }
LITERT_UNPACKED=/dev/shm/ltunpack/google /dev/shm/ltvenv/bin/python distill/inject_litertlm.py --litert-lm $HOME/.venvs/litertlm/bin/litert-lm --mobile runs/mobile/gptq-$T --activation-type fp32 \
  --no-prefill-1024 --tflite-out runs/mobile/${T}_main.tflite --out runs/mobile/$T.litertlm > logs/inject_$T.log 2>&1 || { log "inject failed"; exit 1; }
/dev/shm/ltvenv/bin/python /dev/shm/litertlm-fork/contrib/mobile_fused_attention/python/rewrite_mobile_attention.py \
  runs/mobile/${T}_main.tflite runs/mobile/${T}_fused.tflite > logs/fuse_$T.log 2>&1 || { log "fuse failed"; exit 1; }
rm -f runs/mobile/${T}_main.tflite runs/mobile/$T.litertlm; rm -rf runs/mobile/$T.litertlm.dir; log "$T exported"
nohup python3 eval/mfa_server.py --dir /dev/shm/e2bfin.dir --main runs/mobile/${T}_fused.tflite --fused --weight-cache runs/mobile/rep-$T.wcache \
  --ctx 4096 --workers 2 --threads 8 --port 8613 > logs/mfa_$T.log 2>&1 &
echo $! > logs/mfa_$T.pid
until curl -s localhost:8613/v1/models > /dev/null; do sleep 20; done; log "$T server up :8613 pid $(cat logs/mfa_$T.pid)"
for S in "${DOMS[@]}"; do read D SP TR G <<< "$S"
  COMPRESS_STYLE=grouped python3 eval/compress_pass.py --src runs/student/s5-$D-e2bOPD --out runs/student/c2-$D-$T --url http://127.0.0.1:8613/v1 \
    --ratio 0.75 --chunk-chars 1600 --max-tokens 2200 --parallel 2 >> logs/compress_c2-$D.log 2>&1
  judge_all c2-$D-$T $D $SP $TR $G s5-$D-e2bOPD
  for X in "s5-$D-e2bOPD" "c1-$D-e4bOPD"; do [ -d runs/student/$X ] && python3 eval/judge_readability.py --a runs/student/$X --b runs/student/c2-$D-$T $J \
    --out reports/readability_haiku_c2vs${X}.json 2>&1 | tail -1 | tee -a $R; done
  python3 distill/convert_targets.py --journals runs/student/$D-e2bOPD --only $SP --urls http://127.0.0.1:8613/v1 --model x --parallel 2 $S5 \
    --out runs/convert/s5-$D-$T > logs/s5-$D-$T.log 2>&1 || log "s5 $D convert rc=$?"
  python3 eval/prose_dir.py runs/convert/s5-$D-$T runs/student/$D-e2bOPD runs/student/s5-$D-$T s5-$D-$T >> logs/s5-$D-$T.log 2>&1
  judge_all s5-$D-$T $D $SP $TR $G
done
wait $PJ; log "NIGHT DONE"
