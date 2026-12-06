#!/usr/bin/env bash
# 2026-10-28 compression DPO round 3: fresh on-policy samples from e2bC3 + Haiku repair of failed chunks -> e2bC4 from e2bC3.
# (round 2 header kept below) (E2B): r1 samples (on-policy for e2bC1) re-judged 2-stage, all-k pairs, length as gate
# (distill/compress_dpo_pairs2.py) -> DPO e2bC3 from e2bC1 (RPO nll 1.0, beta 0.2, label smoothing 0.1, 2 GPUs) -> LiteRT
# -> after HV EVAL DONE: c2 on msdev/q12/ali20 (2-stage retention) + readability vs e2bC2 + list regression.
set -uo pipefail
cd /home/luigi/meeting-summarizer; R=reports/compress_dpo.txt; PY=~/.venvs/vllm/bin/python
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
J="--judge-url haiku --judge-model haiku"
S5="--max-journal-chars 3900 --segment-min 20 --dense-list 500 --list-cap 30 --list-frac 1.0 --no-overview"
DOMS=("msdev data/split_msdev.json data/moneyshow/transcripts runs/v2/ms-gold-dev"
      "q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000"
      "ali20 data/split_ali20.json data/alimeeting/transcripts runs/v2/ali-gold")
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
T=e2bC4
until grep -q "DPO R2 DONE" $R; do sleep 120; done
log "== DPO r3 samples from e2bC3 (:8616), new chunks 120-239"
python3 distill/compress_dpo_pairs.py --url http://127.0.0.1:8616/v1 --k 4 --n-chunks 120 --offset 120 --parallel 4 --min-gap 0.03 \
  --samples data/train/compress_dpo_r3_samples.jsonl --out data/train/compress_dpo_r3_r1style.jsonl > logs/compress_dpo_r3s.log 2>&1 || { log "sampling failed"; exit 1; }
python3 distill/compress_dpo_pairs2.py --samples data/train/compress_dpo_r3_samples.jsonl --verified data/train/compress_dpo_r3_verified.jsonl \
  --repair --out data/train/compress_dpo_r3.jsonl > logs/compress_dpo_r3.log 2>&1 || { log "pairs failed"; exit 1; }
log "$(grep repair: logs/compress_dpo_r3.log) $(tail -1 logs/compress_dpo_r3.log)"
cat data/train/compress_dpo_r2.jsonl data/train/compress_dpo_r3.jsonl > data/train/compress_dpo_r23.jsonl
$PY -m torch.distributed.run --nproc_per_node 2 distill/sft_mobile_qat.py --base unsloth/gemma-4-E2B-it-qat-mobile \
  --init-lora $(ls -d runs/sft/e2bC3/epoch*/qat_lora.safetensors | tail -1) --rows data/train/compress_dpo_r3.jsonl --dpo --beta 0.2 --nll 1.0 \
  --label-smooth 0.1 --lr 1e-5 --epochs 2 --accum 4 --val-sessions 4 --weight-fq off --out runs/sft/$T > logs/sft_$T.log 2>&1 || { log "dpo failed"; exit 1; }
log "$T $(grep -i 'val' logs/sft_$T.log | tail -3 | tr '\n' ' ')"
L=$(ls -d runs/sft/$T/epoch*/qat_lora.safetensors | tail -1)
CUDA_VISIBLE_DEVICES=1 $PY distill/gptq_mobile.py --base unsloth/gemma-4-E2B-it-qat-mobile --lora $L --damp 0.001 --out runs/mobile/gptq-$T > logs/gptq_$T.log 2>&1 || { log "gptq failed"; exit 1; }
LITERT_UNPACKED=/dev/shm/ltunpack/google /dev/shm/ltvenv/bin/python distill/inject_litertlm.py --litert-lm $HOME/.venvs/litertlm/bin/litert-lm --mobile runs/mobile/gptq-$T --activation-type fp32 \
  --no-prefill-1024 --tflite-out runs/mobile/${T}_main.tflite --out runs/mobile/$T.litertlm > logs/inject_$T.log 2>&1 || { log "inject failed"; exit 1; }
/dev/shm/ltvenv/bin/python /dev/shm/litertlm-fork/contrib/mobile_fused_attention/python/rewrite_mobile_attention.py \
  runs/mobile/${T}_main.tflite runs/mobile/${T}_fused.tflite > logs/fuse_$T.log 2>&1 || { log "fuse failed"; exit 1; }
rm -f runs/mobile/${T}_main.tflite runs/mobile/$T.litertlm; rm -rf runs/mobile/$T.litertlm.dir; log "$T exported"
kill $(cat logs/mfa_e2bC3.pid) 2>/dev/null; sleep 5
nohup python3 eval/mfa_server.py --dir /dev/shm/e2bfin.dir --main runs/mobile/${T}_fused.tflite --fused --weight-cache runs/mobile/rep-$T.wcache \
  --ctx 4096 --workers 4 --threads 8 --port 8617 > logs/mfa_$T.log 2>&1 &
echo $! > logs/mfa_$T.pid
until curl -s localhost:8617/v1/models > /dev/null; do sleep 20; done; log "$T server up :8617"
for S in "${DOMS[@]}"; do read D SP TR G <<< "$S"; t=c2-$D-$T
  COMPRESS_STYLE=grouped python3 eval/compress_pass.py --src runs/student/s5-$D-e2bOPD --out runs/student/$t --url http://127.0.0.1:8617/v1 \
    --ratio 0.75 --chunk-chars 1600 --max-tokens 2200 --parallel 4 >> logs/compress_$t.log 2>&1
  python3 eval/judge_prose.py --units --candidate runs/student/$t $J --parallel 8 --split $SP --gold $G --out reports/judge_prose_haiku_$t.json 2>&1 | tail -1 | tee -a $R
  python3 eval/judge_prose_tx.py --candidate runs/student/$t $J --split $SP --transcripts $TR --out reports/judge_prose_tx_haiku_$t.json 2>&1 | tail -1 | tee -a $R
  python3 eval/judge_retention.py --orig runs/student/s5-$D-e2bOPD --short runs/student/$t $J --verify-url sonnet --parallel 8 --out reports/retention_hv_$t.json 2>&1 | tail -1 | tee -a $R
  python3 eval/judge_readability.py --a runs/student/c2-$D-e2bC3 --b runs/student/$t $J --out reports/readability_haiku_c2$T-vs-c2-$D-e2bC3.json 2>&1 | tail -1 | tee -a $R
  python3 distill/convert_targets.py --journals runs/student/$D-e2bOPD --only $SP --urls http://127.0.0.1:8617/v1 --model x --parallel 4 $S5 \
    --out runs/convert/s5-$D-$T > logs/s5-$D-$T.log 2>&1 || log "s5 $D convert rc=$?"
  python3 eval/prose_dir.py runs/convert/s5-$D-$T runs/student/$D-e2bOPD runs/student/s5-$D-$T s5-$D-$T >> logs/s5-$D-$T.log 2>&1
  python3 eval/judge_prose.py --units --candidate runs/student/s5-$D-$T $J --parallel 8 --split $SP --gold $G --out reports/judge_prose_haiku_s5-$D-$T.json 2>&1 | tail -1 | tee -a $R
done
log "DPO R3 DONE"
