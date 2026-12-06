#!/usr/bin/env bash
# 2026-11-04: prose500 on the dev splits (msdev 10, ali20 20, q12 13) for dpozs1 (GPU0) and zero-shot QAD Q4_0 (GPU1). No judge (quota).
cd /home/luigi/meeting-summarizer; BIN=$HOME/llama.cpp-lfm3/build-cuda/bin; R=reports/lfm3_dev2_gen.txt
log() { echo "$(date +%m-%d\ %H:%M) $*" >> $R; }
run() {  # tag gguf gpu port
  CUDA_VISIBLE_DEVICES=$3 $BIN/llama-server -m $2 --jinja -ngl 99 -c 196608 -fa on -ctk q4_0 -ctv q4_0 --port $4 > logs/lfm3_dev2_$1_server.log 2>&1 & SV=$!
  until curl -sf localhost:$4/v1/models >/dev/null; do sleep 3; kill -0 $SV 2>/dev/null || { log "$1 server died"; return 1; }; done
  for S in "msdev data/split_msdev.json data/moneyshow/transcripts" "ali20 data/split_ali20.json data/alimeeting/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts"; do read P SP TR <<< "$S"
    python3 eval/onepass_summary.py --url http://127.0.0.1:$4/v1 --model lfm3 --prose500 --max-tokens 1000 --temperature 0.7 --seed 2 --split $SP --transcripts $TR --out runs/student/dev2-$1-$P
  done
  kill $SV; sleep 5; log "GEN DONE $1"
}
run dpozs1 runs/lfm3/dpozs1-Q4_0.gguf 0 8661 &
run zs runs/lfm3_screen/models/LFM3-1.7B-QAD-Q4_0.gguf 1 8662 &
wait
