#!/usr/bin/env bash
# 2026-11-05: 500F on synthetic dev (40 sessions, 42-191 min) + 4 COSCUP panels (X-ASR + Nemotron-3): zero-shot vs p500f1 k=3, Qwen3.8-27B k=1.
# Report: reports/lfm3_synthdev.txt, verdicts: reports/synthdev/. Teacher runs only when the DPO chain cannot need the GPUs meanwhile.
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
BIN=$HOME/llama.cpp-lfm3/build-cuda/bin; R=reports/lfm3_synthdev.txt; TX=data/synth_dev/tx_all; mkdir -p reports/synthdev
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
SPL=("syn data/split_synthdev.json" "cos data/split_coscup4.json")
gen() {  # tag gguf gpu port
  CUDA_VISIBLE_DEVICES=$3 $BIN/llama-server -m $2 --jinja -ngl 99 -c 196608 -fa on -ctk q4_0 -ctv q4_0 --parallel 2 --port $4 > logs/lfm3_sd_$1.log 2>&1 & local SV=$!
  until curl -sf localhost:$4/v1/models >/dev/null; do sleep 3; kill -0 $SV 2>/dev/null || { log "$1 server died"; return 1; }; done
  for s in 1 2 3; do for S in "${SPL[@]}"; do read P SP <<< "$S"
    python3 eval/onepass_summary.py --url http://127.0.0.1:$4/v1 --model lfm3 --prose500f --max-tokens 1000 --parallel 2 --seed $s \
      --split $SP --transcripts $TX --out runs/student/sd-$1-$P-s$s > /dev/null 2>&1
  done; done; kill $SV; wait $SV; log "GEN DONE $1"
}
gen zs runs/lfm3_screen/models/LFM3-1.7B-QAD-Q4_0.gguf 0 8683 & A=$!
gen p500f1 runs/lfm3/p500f1-Q4_0.gguf 1 8684 & B=$!
wait $A $B
judge() {  # candidate split out
  python3 eval/judge_prose_tx.py --candidate $1 --judge-url haiku --judge-model haiku --parallel 4 --retrieve-uncited \
    --split $2 --transcripts $TX --out $3 2>&1 | tail -n 1 >> $R
}
arm() { for s in 1 2 3; do for S in "${SPL[@]}"; do read P SP <<< "$S"
  judge runs/student/sd-$1-$P-s$s $SP reports/synthdev/tx_$1-$P-s$s.json & done; wait; done; log "JUDGE DONE $1"; }
( arm zs ) & J0=$!; ( arm p500f1 ) & J1=$!
# Teacher: both GPUs. Before 08:30 it ends well ahead of the chain's DPO (~09:35); otherwise wait for the chain.
if [ "$(date +%H%M)" -ge 0830 ] && ! grep -q "FDPO DONE\|failed" reports/lfm3_p500f_dpo.txt; then
  log "teacher waits for FDPO"; until grep -q "FDPO DONE\|failed" reports/lfm3_p500f_dpo.txt; do sleep 120; done
fi
CUDA_VISIBLE_DEVICES=0,1 ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8640 \
  --max-context 98304 --kv-capacity auto --max-concurrency 2 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/lfm3_sd_q38.log 2>&1 & SV=$!
until curl -sf localhost:8640/v1/models >/dev/null; do sleep 5; kill -0 $SV 2>/dev/null || { log "q38 server died"; exit 1; }; done
for S in "${SPL[@]}"; do read P SP <<< "$S"
  python3 eval/onepass_summary.py --url http://127.0.0.1:8640/v1 --model q38 --prose500f --max-tokens 1000 --parallel 2 \
    --split $SP --transcripts $TX --out runs/student/sd-q38-$P-s1 > /dev/null 2>&1
done; kill $SV; wait $SV; log "GEN DONE q38"
wait $J0 $J1
for S in "${SPL[@]}"; do read P SP <<< "$S"
  judge runs/student/sd-q38-$P-s1 $SP reports/synthdev/tx_q38-$P-s1.json
done
log "SYNTHDEV DONE"
