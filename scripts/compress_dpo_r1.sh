#!/usr/bin/env bash
# 2026-10-28 compression RL round 1 (E2B): on-policy pairs from e2bC1 (:8613, 4 workers) judged by Haiku -> DPO e2bC2 from
# e2bC1/epoch1 (ref = start LoRA, RPO nll 0.5) -> LiteRT -> c3 on msdev/q12/ali20 + list regression s5-e2bC2.
set -uo pipefail
cd /home/luigi/meeting-summarizer; R=reports/compress_dpo.txt; PY=~/.venvs/vllm/bin/python
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
J="--judge-url haiku --judge-model haiku"
S5="--max-journal-chars 3900 --segment-min 20 --dense-list 500 --list-cap 30 --list-frac 1.0 --no-overview"
DOMS=("msdev data/split_msdev.json data/moneyshow/transcripts runs/v2/ms-gold-dev"
      "q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000"
      "ali20 data/split_ali20.json data/alimeeting/transcripts runs/v2/ali-gold")
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
judge_all() { local t=$1 SP=$2 TR=$3 G=$4
  [ -f reports/judge_prose_haiku_$t.json ] || python3 eval/judge_prose.py --units --candidate runs/student/$t $J --parallel 8 --split $SP --gold $G --out reports/judge_prose_haiku_$t.json 2>&1 | tail -1 | tee -a $R
  [ -f reports/judge_prose_tx_haiku_$t.json ] || python3 eval/judge_prose_tx.py --candidate runs/student/$t $J --split $SP --transcripts $TR --out reports/judge_prose_tx_haiku_$t.json 2>&1 | tail -1 | tee -a $R
  [ -n "${5:-}" ] && { [ -f reports/retention_haiku_$t.json ] || python3 eval/judge_retention.py --orig runs/student/$5 --short runs/student/$t $J --parallel 8 --out reports/retention_haiku_$t.json 2>&1 | tail -1 | tee -a $R; }; true; }
log "== DPO r1 pairs"
python3 distill/compress_dpo_pairs.py --url http://127.0.0.1:8613/v1 --k 4 --n-chunks 120 --parallel 4 --min-gap 0.03 \
  --samples data/train/compress_dpo_r1_samples.jsonl --out data/train/compress_dpo_r1.jsonl > logs/compress_dpo_r1.log 2>&1
log "$(tail -1 logs/compress_dpo_r1.log)"
CUDA_VISIBLE_DEVICES=1 $PY distill/sft_mobile_qat.py --base unsloth/gemma-4-E2B-it-qat-mobile --init-lora runs/sft/e2bC1/epoch1/qat_lora.safetensors \
  --rows data/train/compress_dpo_r1.jsonl --dpo --beta 0.1 --nll 0.5 --lr 2e-5 --epochs 1 --accum 8 --val-sessions 4 --weight-fq off \
  --out runs/sft/e2bC2 > logs/sft_e2bC2.log 2>&1 || { log "dpo failed"; exit 1; }
log "e2bC2 $(grep -i 'val' logs/sft_e2bC2.log | tail -2 | tr '\n' ' ')"
T=e2bC2 L=$(ls -d runs/sft/e2bC2/epoch*/qat_lora.safetensors | tail -1)
CUDA_VISIBLE_DEVICES=1 $PY distill/gptq_mobile.py --base unsloth/gemma-4-E2B-it-qat-mobile --lora $L --damp 0.001 --out runs/mobile/gptq-$T > logs/gptq_$T.log 2>&1 || { log "gptq failed"; exit 1; }
LITERT_UNPACKED=/dev/shm/ltunpack/google /dev/shm/ltvenv/bin/python distill/inject_litertlm.py --litert-lm $HOME/.venvs/litertlm/bin/litert-lm --mobile runs/mobile/gptq-$T --activation-type fp32 \
  --no-prefill-1024 --tflite-out runs/mobile/${T}_main.tflite --out runs/mobile/$T.litertlm > logs/inject_$T.log 2>&1 || { log "inject failed"; exit 1; }
/dev/shm/ltvenv/bin/python /dev/shm/litertlm-fork/contrib/mobile_fused_attention/python/rewrite_mobile_attention.py \
  runs/mobile/${T}_main.tflite runs/mobile/${T}_fused.tflite > logs/fuse_$T.log 2>&1 || { log "fuse failed"; exit 1; }
rm -f runs/mobile/${T}_main.tflite runs/mobile/$T.litertlm; rm -rf runs/mobile/$T.litertlm.dir; log "$T exported"
kill $(cat logs/mfa_e2bC1.pid); sleep 5
nohup python3 eval/mfa_server.py --dir /dev/shm/e2bfin.dir --main runs/mobile/${T}_fused.tflite --fused --weight-cache runs/mobile/rep-$T.wcache \
  --ctx 4096 --workers 4 --threads 8 --port 8614 > logs/mfa_$T.log 2>&1 &
echo $! > logs/mfa_$T.pid
until curl -s localhost:8614/v1/models > /dev/null; do sleep 20; done; log "$T server up :8614"
for S in "${DOMS[@]}"; do read D SP TR G <<< "$S"
  COMPRESS_STYLE=grouped python3 eval/compress_pass.py --src runs/student/s5-$D-e2bOPD --out runs/student/c2-$D-$T --url http://127.0.0.1:8614/v1 \
    --ratio 0.75 --chunk-chars 1600 --max-tokens 2200 --parallel 4 >> logs/compress_c2-$D-$T.log 2>&1
  judge_all c2-$D-$T $SP $TR $G s5-$D-e2bOPD
  for X in "s5-$D-e2bOPD" "c2-$D-e2bC1"; do python3 eval/judge_readability.py --a runs/student/$X --b runs/student/c2-$D-$T $J \
    --out reports/readability_haiku_c2$T-vs-$X.json 2>&1 | tail -1 | tee -a $R; done
  python3 distill/convert_targets.py --journals runs/student/$D-e2bOPD --only $SP --urls http://127.0.0.1:8614/v1 --model x --parallel 4 $S5 \
    --out runs/convert/s5-$D-$T > logs/s5-$D-$T.log 2>&1 || log "s5 $D convert rc=$?"
  python3 eval/prose_dir.py runs/convert/s5-$D-$T runs/student/$D-e2bOPD runs/student/s5-$D-$T s5-$D-$T >> logs/s5-$D-$T.log 2>&1
  judge_all s5-$D-$T $SP $TR $G
done
log "DPO R1 DONE"
