#!/usr/bin/env bash
# LFM3-1.7B chain (replaces the first halves of lfm3_sft.sh / lfm3_rl.sh, which used plain Q4_0):
# stage 1 SFT (already training: distill/lfm3_sft.py -> runs/lfm3/sft1) -> merge -> GGUF -> imatrix Q4_0 -> KL -> eval;
# stage 2 sequence-level OPD round 1 (sft1 rollouts on split_opd_*, Gemma-4-31B re-answers) -> SFT from sft1 -> same export + eval.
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

while pgrep -f "lfm3_sft.py.*--out $O/sft1" >/dev/null; do sleep 60; done
[ -f $O/sft1/epoch0/adapter_model.safetensors ] || { log "sft1 failed (no adapter)"; exit 1; }
log "sft1 $(grep 'val loss' $O/logs/sft_sft1.log | tr '\n' ' ')"
export_ sft1 $O/sft1/epoch0 || exit 1
bash scripts/lfm3_eval.sh sft1 $O/sft1-Q4_0.gguf
log "SFT1 DONE"

SP=8162
$BIN/llama-server -m $O/sft1-Q4_0.gguf -ngl 99 -c 131072 -np 4 --jinja --swa-full --port $SP --alias rt > $O/logs/rollout_srv.log 2>&1 & P1=$!
until curl -sf localhost:$SP/health >/dev/null; do sleep 3; done
A="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096 --notes-per-window 8 --dump-prompts"
for d in "ms data/moneyshow/transcripts" "ali data/alimeeting/transcripts" "ivod data/v2/transcripts"; do read D TR <<< "$d"
  python3 eval/realtime_agent.py --url http://127.0.0.1:$SP/v1 --model rt --parallel 4 --split data/split_opd_$D.json \
    --transcripts $TR --phone-pp 34.6 --phone-tg 7.0 --out $O/rollout/opd-$D-sft1 $A > $O/logs/rollout_$D.log 2>&1
  log "rollout $D: $(ls $O/rollout/opd-$D-sft1/*.json | wc -l) sessions"
done
kill $P1; wait $P1 2>/dev/null
$BIN/llama-server -m $JG -ngl 99 -c 65536 -np 8 --jinja --port 8751 --alias teacher > $O/logs/teacher.log 2>&1 & P2=$!
until curl -sf localhost:8751/health >/dev/null; do sleep 5; done
log "teacher up pid $P2"
$PY distill/lfm3_opd_seq.py --traces $O/rollout/opd-{ms,ali,ivod}-sft1 --url http://127.0.0.1:8751/v1 --parallel 8 \
  --replay data/train/dense_conv_rows_rc.jsonl --replay-n 120 --out data/train/lfm3_opd1.jsonl 2>&1 | grep -v -i warn | tee -a $R
kill $P2; wait $P2 2>/dev/null
T=opd1
$PY distill/lfm3_sft.py --base $B --init-lora $O/sft1/epoch0 --rows data/train/lfm3_opd1.jsonl --epochs 2 --lr 5e-5 --accum 16 \
  --val-sessions 1 --out $O/$T > $O/logs/sft_$T.log 2>&1 || { log "$T sft failed"; exit 1; }
log "$T $(grep 'val loss' $O/logs/sft_$T.log | tr '\n' ' ')"
export_ $T $O/$T/epoch1 || exit 1
bash scripts/lfm3_eval.sh $T $O/$T-Q4_0.gguf
log "OPD1 DONE"
