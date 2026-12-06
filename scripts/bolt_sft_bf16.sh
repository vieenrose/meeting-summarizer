#!/usr/bin/env bash
# 2026-10-31 Bolt-E4B BF16 LoRA SFT (language model only) on agent_sft_rows_v6 + dense_mix_RC -> merge -> LiteRT int4 b32 4k -> 3-domain eval.
set -uo pipefail
cd /home/luigi/meeting-summarizer; PY=~/.venvs/lfm3/bin/python; R=reports/bolt.txt; W=/media/big-disk-2/bolt
export CUDA_VISIBLE_DEVICES=0,1 PYTORCH_ALLOC_CONF=expandable_segments:True
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
mkdir -p runs/sft/boltS1
~/.venvs/lfm3/bin/torchrun --nproc_per_node 2 distill/lfm3_sft.py --base $W/bf16 --rows data/train/agent_sft_rows_v6.jsonl data/train/dense_mix_RC.jsonl \
  --epochs 1 --lr 1e-4 --rank 32 --accum 16 --targets 're:.*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$' \
  --out runs/sft/boltS1 > logs/sft_boltS1.log 2>&1 || { log "boltS1 sft failed"; exit 1; }
log "boltS1 $(grep 'val loss' logs/sft_boltS1.log | tr '\n' ' ')"
$PY distill/lfm3_merge.py $W/bf16 runs/sft/boltS1/epoch0 $W/merged-boltS1 > logs/merge_boltS1.log 2>&1 || { log "boltS1 merge failed"; exit 1; }
bash scripts/bolt_lt_export.sh $W/merged-boltS1 $W/boltS1_int4_4k.litertlm > logs/ltexport_boltS1.log 2>&1 || { log "boltS1 litert export failed"; exit 1; }
bash scripts/bolt_lt_eval.sh boltltS1 $W/boltS1_int4_4k.litertlm $W/bf16 > logs/lteval_boltS1.log 2>&1
log "boltltS1 eval done (see reports/lfm3.txt)"
