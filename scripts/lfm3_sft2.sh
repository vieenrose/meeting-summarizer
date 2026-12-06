#!/usr/bin/env bash
# sft2 = LiquidAI official recipe arm (model card / lfm3_sft_with_trl): r16 a32 dropout .05, no gate_proj, lr 2e-4 cosine 5% warmup, eff batch 16, 1 epoch.
# max-len kept at 16384: longest row 15665 tok, so nothing is truncated; official 4096 would drop 1170/1810 v6 rows (system prompt cut otherwise).
set -uo pipefail
cd /home/luigi/meeting-summarizer; R=reports/lfm3.txt; O=runs/lfm3; PY=~/.venvs/lfm3/bin/python
B=/media/big-disk-2/lfm3/LFM3-1.7B; W=/media/big-disk-2/lfm3; LC=/home/luigi/llama.cpp-lfm3; BIN=$LC/build-cuda/bin
JG=/media/big-disk-2/lfm3_screen_judge/gemma-4-31B_q4_0-it.gguf
export CUDA_VISIBLE_DEVICES=0 PYTORCH_ALLOC_CONF=expandable_segments:True VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
export_() { # tag lora-dir
  local T=$1
  $PY distill/lfm3_merge.py $B $2 $W/merged-$T > $O/logs/merge_$T.log 2>&1 || { log "$T merge failed"; return 1; }
  $PY $LC/convert_hf_to_gguf.py $W/merged-$T --outtype bf16 --outfile $W/$T-bf16.gguf > $O/logs/conv_$T.log 2>&1 || { log "$T convert failed"; return 1; }
  $BIN/llama-imatrix -m $W/$T-bf16.gguf -f $O/calib.txt -c 2048 --chunks 60 -ngl 99 -o $W/$T.imatrix > $O/logs/imat_$T.log 2>&1
  $BIN/llama-quantize --imatrix $W/$T.imatrix $W/$T-bf16.gguf $O/$T-Q4_0.gguf Q4_0 > $O/logs/quant_$T.log 2>&1 || { log "$T quant failed"; return 1; }
  $BIN/llama-perplexity -m $W/$T-bf16.gguf -f $O/kl.txt -c 2048 --chunks 30 -ngl 99 --kl-divergence-base $W/$T.kld > $O/logs/klb_$T.log 2>&1
  $BIN/llama-perplexity -m $O/$T-Q4_0.gguf -c 2048 --kl-divergence-base $W/$T.kld --kl-divergence -ngl 99 > $O/logs/kl_$T.log 2>&1
  log "$T imatrix Q4_0 written; KL vs own bf16 $(grep -E 'Mean    KLD' $O/logs/kl_$T.log | awk '{print $3}'), same top1 $(grep 'Same top' $O/logs/kl_$T.log | awk '{print $4}')%"
  rm -f $W/$T.kld; }

while ! grep -q "OPD1 DONE\|opd1 .*failed" $R; do sleep 120; done
while pgrep -f "^bash scripts/lfm3_eval.sh" >/dev/null; do sleep 60; done
T=sft2; log "$T start (official LiquidAI recipe)"
$PY distill/lfm3_sft.py --base $B --rows data/train/agent_sft_rows_v6.jsonl data/train/dense_mix_RC.jsonl --epochs 1 --lr 2e-4 \
  --rank 16 --alpha 32 --dropout 0.05 --targets q_proj,k_proj,v_proj,o_proj,in_proj,out_proj,w1,w2,w3 --warmup-ratio 0.05 \
  --accum 16 --max-len 16384 --drop-long --out $O/$T > $O/logs/sft_$T.log 2>&1 || { log "$T sft failed"; exit 1; }
log "$T $(grep 'val loss\|over max-len' $O/logs/sft_$T.log | tr '\n' ' ')"
export_ $T $O/$T/epoch0 || exit 1
bash scripts/lfm3_eval.sh $T $O/$T-Q4_0.gguf
log "SFT2 DONE"
