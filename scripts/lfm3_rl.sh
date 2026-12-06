#!/usr/bin/env bash
# LFM3 stage 2 = one round of on-policy distillation, adapted (sequence level, cross-tokenizer):
# sft1 rollouts on the OPD round-1 train sessions (split_opd_{ms,ali,ivod}) -> Gemma-4-31B re-answers each reading call
# -> SFT from the sft1 LoRA (lr 5e-5, 2 epochs, as e2bOPD) with 120 dense-list replay rows -> GGUF Q4_0 -> eval.
set -uo pipefail
cd /home/luigi/meeting-summarizer; R=reports/lfm3.txt; O=runs/lfm3; PY=~/.venvs/lfm3/bin/python
B=/media/big-disk-2/lfm3/LFM3-1.7B; W=/media/big-disk-2/lfm3; LC=/home/luigi/llama.cpp-lfm3; BIN=$LC/build-cuda/bin
JG=/media/big-disk-2/lfm3_screen_judge/gemma-4-31B_q4_0-it.gguf
export CUDA_VISIBLE_DEVICES=0 VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
until grep -q "SFT1 DONE" $R; do sleep 60; done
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
$PY distill/lfm3_merge.py $B $O/$T/epoch1 $W/merged-$T > $O/logs/merge_$T.log 2>&1 || { log "merge failed"; exit 1; }
$PY $LC/convert_hf_to_gguf.py $W/merged-$T --outtype bf16 --outfile $W/$T-bf16.gguf > $O/logs/conv_$T.log 2>&1 || { log "convert failed"; exit 1; }
$BIN/llama-quantize $W/$T-bf16.gguf $O/$T-Q4_0.gguf Q4_0 > $O/logs/quant_$T.log 2>&1 || { log "quant failed"; exit 1; }
bash scripts/lfm3_eval.sh $T $O/$T-Q4_0.gguf
log "OPD1 DONE"
