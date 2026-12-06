#!/usr/bin/env bash
# 2026-11-03 overnight: after SFT2 (192k) merge both SFT arms (154 rows vs enriched), Q4_0, prose500 on the 12-session selection split
# (llama-server -c 196608 KV q4_0), Haiku judge_prose_tx; two-point data comparison + zero-shot QAD reference.
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
PY=~/.venvs/lfm3/bin/python; B=/media/big-disk-2/lfm3/LFM3-1.7B; W=/media/big-disk-2/lfm3; LC=$HOME/llama.cpp-lfm3; BIN=$LC/build-cuda/bin; R=reports/lfm3_p500_post2.txt
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
until grep -q "LFM3 P500B SFT DONE" logs/lfm3_p500_sft2.log; do sleep 60; done
grep -q "SFT OK" logs/lfm3_p500_sft2.log || { log "SFT2 failed"; exit 1; }
log "$(grep 'SFT OK' logs/lfm3_p500_sft2.log)"
mkdir -p runs/lfm3
arm() {  # tag lora gpu port
  CUDA_VISIBLE_DEVICES=$3 $PY distill/lfm3_merge.py $B $2 $W/merged-$1 || return 1
  $PY $LC/convert_hf_to_gguf.py $W/merged-$1 --outtype bf16 --outfile $W/$1-bf16.gguf || return 1
  $BIN/llama-quantize $W/$1-bf16.gguf runs/lfm3/$1-Q4_0.gguf Q4_0 || return 1
}
gen() {  # tag gguf gpu port
  CUDA_VISIBLE_DEVICES=$3 $BIN/llama-server -m $2 --jinja -ngl 99 -c 196608 -fa on -ctk q4_0 -ctv q4_0 --port $4 > logs/lfm3_post2_$1.log 2>&1 & SV=$!
  until curl -sf localhost:$4/v1/models >/dev/null; do sleep 3; kill -0 $SV 2>/dev/null || { log "$1 server died"; return 1; }; done
  for S in "ms data/moneyshow/transcripts" "ali data/alimeeting/transcripts" "ivod data/v2/transcripts"; do read P TR <<< "$S"
    python3 eval/onepass_summary.py --url http://127.0.0.1:$4/v1 --model lfm3 --prose500 --max-tokens 1000 --split reports/p500sel/sel_$P.json --transcripts $TR --out runs/student/s6-sel-$P-$1
  done; kill $SV; sleep 5
  for S in "ms data/moneyshow/transcripts" "ali data/alimeeting/transcripts" "ivod data/v2/transcripts"; do read P TR <<< "$S"
    python3 eval/judge_prose_tx.py --candidate runs/student/s6-sel-$P-$1 --judge-url haiku --judge-model haiku --parallel 8 \
      --split reports/p500sel/sel_$P.json --transcripts $TR --out reports/p500sel/selres_$P-$1.json 2>&1 | tail -1 | tee -a $R
  done; log "EVAL DONE $1"
}
( arm p500a $W/lora-p500/epoch1 0 && gen p500a runs/lfm3/p500a-Q4_0.gguf 0 8651 ) &
( arm p500b $W/lora-p500b/epoch1 1 && gen p500b runs/lfm3/p500b-Q4_0.gguf 1 8652 ) &
wait $(jobs -p)
CUDA_VISIBLE_DEVICES=0 true; gen zs runs/lfm3_screen/models/LFM3-1.7B-QAD-Q4_0.gguf 0 8653
log "POST2 DONE"
